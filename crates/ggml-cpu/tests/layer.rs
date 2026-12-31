use ggml::{
    Backend, Graph,
    Op::*,
    Params::{self, *},
    Tensor,
};
use vexa_ggml_cpu::Cpu;
fn tensor(w: usize, v: &[f32]) -> Tensor {
    Tensor::new("x", [w, v.len() / w, 1, 1], v.to_vec()).unwrap()
}
fn close(x: &[f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter().zip(y) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}")
    }
}
fn unary(op: ggml::Op, p: Params, x: &[f32]) -> Vec<f32> {
    let mut g = Graph::default();
    let i = g.input(tensor(x.len(), x));
    g.push(op, &[i], p).unwrap();
    Cpu.compute(&g).unwrap();
    g.output().unwrap().values()
}
#[test]
fn rms() {
    close(
        &unary(RMS_NORM, Scalar(0.), &[3., 4.]),
        &[0.84852815, 1.1313709],
    )
}
#[test]
fn softmax() {
    close(
        &unary(SOFT_MAX, None, &[0., 3f32.ln(), f32::NEG_INFINITY]),
        &[0.25, 0.75, 0.],
    )
}
#[test]
fn rope() {
    for (mode, expected) in [
        (false, [0.5403023, 0.84147096, 0., 0.]),
        (true, [0.5403023, 0., 0.84147096, 0.]),
    ] {
        close(
            &unary(ROPE, Rope(vec![1], 10000., mode), &[1., 0., 0., 0.]),
            &expected,
        )
    }
}
#[test]
fn matrix() {
    let mut g = Graph::default();
    let a = g.input(tensor(
        4,
        &[
            1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
        ],
    ));
    let b = g.input(tensor(
        4,
        &[
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 1., 1., 1., 1.,
        ],
    ));
    g.push(MUL_MAT, &[a, b], None).unwrap();
    Cpu.compute(&g).unwrap();
    close(
        &g.output().unwrap().values(),
        &[
            1., 5., 9., 13., 2., 6., 10., 14., 3., 7., 11., 15., 10., 26., 42., 58.,
        ],
    )
}
#[test]
fn views_and_buffers() {
    let t = tensor(2, &[1., 2., 3., 4.]);
    let v = t.permute([1, 0, 2, 3]).unwrap();
    assert_eq!(v.values(), [1., 3., 2., 4.]);
    assert_eq!(t.reshape([4, 1, 1, 1]).unwrap().values(), t.values());
    assert!(t.view([2, 2, 1, 1], t.nb(), 4).is_err());
    let mut b = Cpu.alloc(16, 64).unwrap();
    assert_eq!(b.storage[b.start..].as_ptr() as usize % 64, 0);
    Cpu.set_tensor(&v, &mut b).unwrap();
    let mut result = t;
    Cpu.get_tensor(&b, &mut result).unwrap();
    assert_eq!(result.values(), v.values());
}
#[test]
fn single_llama_layer() -> std::io::Result<()> {
    // mirrors: src/models/llama.cpp::build_arch_graph, one head, no cache
    let mut state = 73u32;
    let mut weight = |g: &mut Graph| {
        let data = (0..16)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as f32 / u32::MAX as f32 - 0.5
            })
            .collect::<Vec<_>>();
        g.input(tensor(4, &data))
    };
    let mut g = Graph::default();
    let tokens = weight(&mut g);
    let x = g.push(GET_ROWS, &[tokens], Rows(vec![0, 2]))?;
    let gain = g.input(tensor(4, &[1.; 4]));
    let norm = |g: &mut Graph, i| {
        let h = g.push(RMS_NORM, &[i], Scalar(1e-5))?;
        g.push(MUL, &[h, gain], None)
    };
    let h = norm(&mut g, x)?;
    let mut project = |g: &mut Graph, i| {
        let w = weight(g);
        g.push(MUL_MAT, &[w, i], None)
    };
    let mut rotate = |g: &mut Graph| {
        let p = project(g, h)?;
        let r = g.push(RESHAPE, &[p], Axes([4, 1, 2, 1]))?;
        let z = g.push(ROPE, &[r], Rope(vec![0, 1], 10000., false))?;
        g.push(RESHAPE, &[z], Axes([4, 2, 1, 1]))
    };
    let q = rotate(&mut g)?;
    let k = rotate(&mut g)?;
    let v = project(&mut g, h)?;
    let scores = g.push(MUL_MAT, &[k, q], None)?;
    let scores = g.push(SCALE, &[scores], Scalar(0.5))?;
    let mask = g.input(tensor(2, &[0., f32::NEG_INFINITY, 0., 0.]));
    let scores = g.push(ADD, &[scores, mask], None)?;
    let probs = g.push(SOFT_MAX, &[scores], None)?;
    let v = g.push(TRANSPOSE, &[v], None)?;
    let v = g.push(CONT, &[v], None)?;
    let att = g.push(MUL_MAT, &[v, probs], None)?;
    let att = project(&mut g, att)?;
    let residual = g.push(ADD, &[x, att], None)?;
    let f = norm(&mut g, residual)?;
    let gate = project(&mut g, f)?;
    let up = project(&mut g, f)?;
    let z = g.push(GLU, &[gate, up], None)?;
    let down = project(&mut g, z)?;
    let output = g.push(ADD, &[residual, down], None)?;
    let final_norm = norm(&mut g, output)?;
    project(&mut g, final_norm)?;
    Cpu.compute(&g)?;
    let logits = g.output()?;
    assert_eq!(logits.ne(), [4, 2, 1, 1]);
    assert!(logits.values().iter().all(|v| v.is_finite()));
    Ok(())
}
