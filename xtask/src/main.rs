//! Generate a deterministic file inventory from a local llama.cpp checkout.
#![forbid(unsafe_code)]
use std::{collections::BTreeMap, env, fs, io, path::Path};

fn classify(path: &str) -> Option<(String, &'static str)> {
    let (area, file) = path.rsplit_once('/')?;
    let module = match area.split('/').next()? {
        "src" => "llama".to_owned(),
        "include" if file == "llama.h" => "llama".into(),
        "common" => "llama::common".into(),
        "tools" if path.starts_with("tools/mtmd/") => "llama-mtmd".into(),
        "ggml" if area == "ggml/src" || path.starts_with("ggml/include/") => {
            if area == "ggml/src"
                && ![".cpp", ".c", ".h", ".hpp"]
                    .iter()
                    .any(|e| file.ends_with(e))
            {
                return None;
            }
            if file.starts_with("gguf") {
                "gguf"
            } else {
                "ggml"
            }
            .into()
        }
        "ggml" if path.starts_with("ggml/src/ggml-") => {
            let name = area.split('/').nth(2)?;
            if name != "ggml-cpu" {
                return Some((name.into(), "todo-backend"));
            }
            name.into()
        }
        _ => return None,
    };
    Some((module, "todo"))
}
fn walk(
    root: &Path,
    dir: &Path,
    rows: &mut BTreeMap<String, (String, &'static str)>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            walk(root, &path, rows)?
        } else if kind.is_file() {
            let relative = path
                .strip_prefix(root)
                .map_err(io::Error::other)?
                .to_string_lossy()
                .replace('\\', "/");
            if let Some(target) = classify(&relative) {
                rows.insert(relative, target);
            }
        }
    }
    Ok(())
}
fn inventory(root: &Path) -> io::Result<String> {
    let mut rows = BTreeMap::new();
    for dir in [
        "src",
        "include",
        "ggml/src",
        "ggml/include",
        "common",
        "tools/mtmd",
    ] {
        walk(root, &root.join(dir), &mut rows)?
    }
    for key in [
        "include/llama.h",
        "ggml/include/ggml.h",
        "ggml/src/gguf.cpp",
    ] {
        if !rows.contains_key(key) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing {key}"),
            ));
        }
    }
    let mut out =
        String::from("# Source map\n\n| Upstream | Rust destination | Status |\n|---|---|---|\n");
    for (path, (target, status)) in rows {
        out.push_str(&format!(
            "| `{}` | `{target}` | {status} |\n",
            path.replace('|', "\\|")
        ))
    }
    Ok(out)
}
mod tiny;
fn main() -> io::Result<()> {
    let path = env::args_os()
        .nth(1)
        .ok_or_else(|| io::Error::other("usage: cargo run -p vexa-xtask -- UPSTREAM"))?;
    if path == "tiny" {
        return std::fs::write("tests/fixtures/tiny.gguf", tiny::build()?);
    }
    let map = inventory(Path::new(&path))?;
    use std::io::Write;
    io::stdout().lock().write_all(map.as_bytes())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kernels() {
        for file in [
            "cuda/a.cu",
            "metal/a.metal",
            "vulkan/shaders/a.comp",
            "sycl/a.hpp",
            "webgpu/a.wgsl",
        ] {
            assert_eq!(
                classify(&format!("ggml/src/ggml-{file}")).unwrap().1,
                "todo-backend"
            )
        }
    }
    #[test]
    fn scope() {
        assert_eq!(classify("ggml/src/gguf.cpp"), Some(("gguf".into(), "todo")));
        assert_eq!(classify("ggml/src/ggml-cpu/arch/x.cpp").unwrap().1, "todo");
        assert!(classify("tools/server/main.cpp").is_none());
    }
    #[test]
    fn missing_source() {
        assert!(inventory(Path::new("absent-source")).is_err())
    }
}
