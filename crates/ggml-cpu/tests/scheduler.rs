use ggml::{Graph, Op, Params, Tensor, Type};
use vexa_ggml_cpu::{
    Scheduler,
    quant::{decode_row, encode_row},
};
#[test]
fn all_matrix_types() -> std::io::Result<()> {
    let serial = Scheduler::new(1)?;
    let parallel = Scheduler::new(4)?;
    let x: Vec<_> = (0..768).map(|i| (i % 31) as f32 - 15.).collect();
    let y: Vec<_> = (0..512).map(|i| (i % 13) as f32 - 6.).collect();
    let mut count = 0;
    for t in (0..=143).filter_map(|id| Type::try_from(id).ok()) {
        let encoded = encode_row(t, &x)?;
        let a = serial.mul_mat(t, 256, &encoded, &y)?;
        let b = parallel.mul_mat(t, 256, &encoded, &y)?;
        assert_eq!(a.ne(), [3, 2, 1, 1]);
        assert_eq!(a.values(), b.values());
        let w = decode_row(t, &encoded)?;
        let mut expected = [0f64; 6];
        for k in 0..256 {
            for r in 0..3 {
                for c in 0..2 {
                    expected[c * 3 + r] += f64::from(w[256 * r + k] * y[256 * c + k]);
                }
            }
        }
        assert_eq!(a.values(), expected.map(|v| v as f32), "{t:?}");
        count += 1
    }
    assert_eq!(count, 37);
    Ok(())
}
#[test]
fn scheduled_graph() -> std::io::Result<()> {
    let pool = Scheduler::new(3)?;
    let mut g = Graph::default();
    let a = g.input(Tensor::new("w", [2, 1, 2, 1], vec![1., 2., 3., 4.])?);
    let b = g.input(Tensor::new(
        "x",
        [2, 1, 4, 2],
        (1..=16).map(|x| x as f32).collect(),
    )?);
    g.push(Op::MUL_MAT, &[a, b], Params::None)?;
    for _ in 0..3 {
        pool.compute(&g)?;
        assert_eq!(
            g.output()?.values(),
            [5., 11., 39., 53., 29., 35., 95., 109.]
        );
    }
    assert!(Scheduler::new(0).is_err());
    assert!(pool.mul_mat(Type::Q4_K, 32, &[0; 144], &[0.; 32]).is_err());
    assert!(pool.mul_mat(Type::F32, 2, &[0; 7], &[0.; 2]).is_err());
    Ok(())
}
