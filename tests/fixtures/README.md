# Reference fixtures

The BERT vocabulary comes from models/ggml-vocab-bert-bge.gguf in the supplied llama.cpp 1.2.0 tree (MIT, ggml authors).

The binary quantization vectors were generated on little-endian Linux by a standalone test harness calling the supplied ggml/src/ggml-quants.c functions. No C object is linked into the Rust project. For each of 16 input rows, use the exact f32 sequence defined in crates/ggml-cpu/tests/blocks.rs::upstream_blocks, taking the first block of the required length. Start each output block zero-filled and call quantize_row_TYPE_ref followed by dequantize_row_TYPE when available.

- blocks.bin contains the packed output in Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q1_0, Q2_0, Q8_K, TQ1_0, TQ2_0, PTQ1_0, MXFP4, NVFP4 order for each row.
- decoded.bin contains the corresponding expanded f32 values, omitting Q8_1 because it has no upstream decoder.
- k.bin contains Q2_K, Q3_K, Q4_K, Q5_K and Q6_K for each row. Each packed block is immediately followed by its 256 expanded f32 values.
- k-edge.bin uses the k.bin layout with the uneven 16-lane groups in verify_k. These mix zero, tiny, positive, constant negative and large signed inputs.
- iq4.bin uses rows 1 through 15 of the original sequence. Each row has an IQ4_NL block and its 32 expanded floats, then an IQ4_XS block and its 256 floats. The Rust IQ4_NL encoder zeroes unused codes for an all-zero block.
- lattice.bin holds 16 rows of IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M blocks. Each block is followed by 256 upstream decoded floats. Byte i in row j starts as (73i + 89j + 17ij) mod 251. Set the first two bytes to j and 0x38, except for IQ1_M where the scale 0x3812 is distributed low nibble first into the upper halves of bytes 49, 51, 53 and 55. These vectors test decoding only.

The lookup data in crates/ggml-cpu/src/quant/grids comes from the supplied ggml/src/ggml-common.h tables named after each file stem with the suffix _grid. Each integer is serialized little-endian, four bytes for IQ3 and eight for IQ1 and IQ2. Copyright the ggml authors under the included MIT license.

## IQ searches

The encoder grids named *-encode.bin are little-endian uint16 entries copied from kgrid_256 and kgrid_512 in iq3xs_init_impl and kgrid_2bit_256, kgrid_2bit_512, kgrid_2bit_1024 and kgrid_1bit_2048 in iq2xs_init_impl. These come from ggml/src/ggml-quants.c in the supplied MIT-licensed source.

The encoder fixtures come from the corresponding quantize_iq* functions, with 16 blocks of 256 inputs each. iq-encode.bin stores IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS and IQ2_XXS for each original row. iq1-encode.bin stores IQ1_S then IQ1_M. iq-weighted.bin stores all seven in that order with importance 0.25 + (i mod 13) / 8. iq-cosine.bin uses the same order with 4096 values from tests/test-quantize-fns.cpp at offset zero. Unless weighted, IQ1_S, IQ2_XS and IQ2_XXS receive unit importance and the other formats receive null weights.

## Tiny inference

Run `cargo run --offline -p vexa-xtask -- tiny` from the workspace root to regenerate tiny.gguf. The seed is 73. The model has 32 embedding dimensions, one head, one layer, 64 feed-forward units and 128 placeholder tokens.

tiny-logits.bin contains 16 consecutive rows of 128 little-endian F32 logits starting with token 1. An independent NumPy computation used double-precision weights expanded from the fixture, RMS normalization, complex-valued RoPE, last-query causal attention over the current prefix, SwiGLU, residuals and greedy selection. Only the golden outputs are required by the Rust tests. These are synthetic reference outputs, not upstream llama.cpp inference results.

## Tokenizers

The 15 ggml-vocab-* GGUF files and their .inp and .out pairs come from models/ in llama.cpp 1.2.0. The tokenizer tables in crates/llama/src/tokenizer are derived from src/unicode-data.cpp in that release (ggml authors, MIT, see LICENSE). Each record holds two little-endian u32 values. categories.bin stores range starts and flags including whitespace. lower.bin and nfd.bin map individual code points to lowercase and normalized forms.

Run cargo test --offline -p vexa-llama-rs --test tokenize -- --test-threads=2 to compare the 694 expected token sequences and exercise byte decoding.

The additional ggml-vocab-nomic-bert-moe.gguf comes from the same release and license. It has no paired reference output. Tests compare equivalent Unicode inputs, vocabulary lookup and decoded text. The small synthetic unigram fixture uses explicit scores to test global path selection.

The Unicode 16 NFC tables come from unicode_combining_class, unicode_decomposition and unicode_composition in src/unicode-data.cpp of that release. Each .bin stores sorted triples of little-endian u32 values. combining_class uses (code point, class, zero), decomposition uses (code point, first, second or zero), and composition uses (first, second, result).

## PLaMo reference comparisons

The synthetic vocabulary in plamo/vocab.txt stores hex UTF-8 bytes and a score per line. IDs 1 through 256 are byte tokens. Each plamo/cases.txt line contains hex input, PLaMo 2 IDs and PLaMo 3 IDs separated by vertical bars. A standalone harness ran the supplied src/llama-vocab.cpp llm_tokenizer_plamo2 class with pre_segment false and true. The harness supplied vocabulary access, UTF-8 conversion and whitespace classification for the characters in these cases. No C++ is required to build or test Rust. Cases cover 20 targeted inputs and 120 seeded combinations, including Japanese text, BOM, marker length limits and UTF-8 fallback.

## BPE boundaries

The pre/ files come from tests/pre-tokenizer in the supplied MIT-licensed release. The Rust test decodes texts.txt escapes, compares code point counts and applies known-mismatches.txt by numeric pre-type as in tests/test-unicode.cpp. All 25 output files are included. Their headers list 47 numeric pre-types. The test verifies type membership, unique IDs, input counts and the number of exclusions. Tests in bpe_profiles.rs separately exercise GGUF metadata and vocabulary merging on small synthetic inputs.
