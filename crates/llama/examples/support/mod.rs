use vexa_llama_rs::Model;
pub fn model() -> std::io::Result<Model> {
    match std::env::args_os().nth(1) {
        Some(path) => Model::load(path, Default::default()),
        None => Model::load_from_reader(
            &include_bytes!("../../../../tests/fixtures/tiny.gguf")[..],
            Default::default(),
        ),
    }
}
