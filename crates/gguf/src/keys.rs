/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_TYPE`.
pub const GENERAL_TYPE: &str = "general.type";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_ARCHITECTURE`.
pub const GENERAL_ARCHITECTURE: &str = "general.architecture";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_QUANTIZATION_VERSION`.
pub const GENERAL_QUANTIZATION_VERSION: &str = "general.quantization_version";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_ALIGNMENT`.
pub const GENERAL_ALIGNMENT: &str = "general.alignment";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_FILE_TYPE`.
pub const GENERAL_FILE_TYPE: &str = "general.file_type";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_SEQUENCE`.
pub const GENERAL_SAMPLING_SEQUENCE: &str = "general.sampling.sequence";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_TOP_K`.
pub const GENERAL_SAMPLING_TOP_K: &str = "general.sampling.top_k";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_TOP_P`.
pub const GENERAL_SAMPLING_TOP_P: &str = "general.sampling.top_p";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_MIN_P`.
pub const GENERAL_SAMPLING_MIN_P: &str = "general.sampling.min_p";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_XTC_PROBABILITY`.
pub const GENERAL_SAMPLING_XTC_PROBABILITY: &str = "general.sampling.xtc_probability";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_XTC_THRESHOLD`.
pub const GENERAL_SAMPLING_XTC_THRESHOLD: &str = "general.sampling.xtc_threshold";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_TEMP`.
pub const GENERAL_SAMPLING_TEMP: &str = "general.sampling.temp";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_PENALTY_LAST_N`.
pub const GENERAL_SAMPLING_PENALTY_LAST_N: &str = "general.sampling.penalty_last_n";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_PENALTY_REPEAT`.
pub const GENERAL_SAMPLING_PENALTY_REPEAT: &str = "general.sampling.penalty_repeat";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_MIROSTAT`.
pub const GENERAL_SAMPLING_MIROSTAT: &str = "general.sampling.mirostat";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_MIROSTAT_TAU`.
pub const GENERAL_SAMPLING_MIROSTAT_TAU: &str = "general.sampling.mirostat_tau";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SAMPLING_MIROSTAT_ETA`.
pub const GENERAL_SAMPLING_MIROSTAT_ETA: &str = "general.sampling.mirostat_eta";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_NAME`.
pub const GENERAL_NAME: &str = "general.name";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_AUTHOR`.
pub const GENERAL_AUTHOR: &str = "general.author";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_VERSION`.
pub const GENERAL_VERSION: &str = "general.version";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_URL`.
pub const GENERAL_URL: &str = "general.url";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_DESCRIPTION`.
pub const GENERAL_DESCRIPTION: &str = "general.description";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_LICENSE`.
pub const GENERAL_LICENSE: &str = "general.license";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SOURCE_URL`.
pub const GENERAL_SOURCE_URL: &str = "general.source.url";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_SOURCE_HF_REPO`.
pub const GENERAL_SOURCE_HF_REPO: &str = "general.source.huggingface.repository";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_TENSOR_EXTRA_NAME`.
pub const GENERAL_TENSOR_EXTRA_NAME: &str = "general.tensor_extra.name";
/// Metadata key from `llama-arch.cpp::LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4`.
pub const GENERAL_TENSOR_EXTRA_PREC_A4: &str = "general.tensor_extra.prec_a4";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_MODEL`.
pub const TOKENIZER_MODEL: &str = "tokenizer.ggml.model";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_PRE`.
pub const TOKENIZER_PRE: &str = "tokenizer.ggml.pre";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_LIST`.
pub const TOKENIZER_LIST: &str = "tokenizer.ggml.tokens";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_TOKEN_TYPE`.
pub const TOKENIZER_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT`.
pub const TOKENIZER_TOKEN_TYPE_COUNT: &str = "tokenizer.ggml.token_type_count";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_SCORES`.
pub const TOKENIZER_SCORES: &str = "tokenizer.ggml.scores";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_MERGES`.
pub const TOKENIZER_MERGES: &str = "tokenizer.ggml.merges";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_BOS_ID`.
pub const TOKENIZER_BOS_ID: &str = "tokenizer.ggml.bos_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_EOS_ID`.
pub const TOKENIZER_EOS_ID: &str = "tokenizer.ggml.eos_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_EOT_ID`.
pub const TOKENIZER_EOT_ID: &str = "tokenizer.ggml.eot_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_EOM_ID`.
pub const TOKENIZER_EOM_ID: &str = "tokenizer.ggml.eom_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_UNK_ID`.
pub const TOKENIZER_UNK_ID: &str = "tokenizer.ggml.unknown_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_SEP_ID`.
pub const TOKENIZER_SEP_ID: &str = "tokenizer.ggml.seperator_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_PAD_ID`.
pub const TOKENIZER_PAD_ID: &str = "tokenizer.ggml.padding_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_CLS_ID`.
pub const TOKENIZER_CLS_ID: &str = "tokenizer.ggml.cls_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_MASK_ID`.
pub const TOKENIZER_MASK_ID: &str = "tokenizer.ggml.mask_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_ADD_BOS`.
pub const TOKENIZER_ADD_BOS: &str = "tokenizer.ggml.add_bos_token";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_ADD_EOS`.
pub const TOKENIZER_ADD_EOS: &str = "tokenizer.ggml.add_eos_token";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_ADD_SEP`.
pub const TOKENIZER_ADD_SEP: &str = "tokenizer.ggml.add_sep_token";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_DNA_AUTO_TAGS`.
pub const TOKENIZER_DNA_AUTO_TAGS: &str = "tokenizer.ggml.dna_auto_tags";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_ADD_PREFIX`.
pub const TOKENIZER_ADD_PREFIX: &str = "tokenizer.ggml.add_space_prefix";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_REMOVE_EXTRA_WS`.
pub const TOKENIZER_REMOVE_EXTRA_WS: &str = "tokenizer.ggml.remove_extra_whitespaces";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_CLEAN_SPACES`.
pub const TOKENIZER_CLEAN_SPACES: &str = "tokenizer.ggml.clean_spaces";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP`.
pub const TOKENIZER_PRECOMPILED_CHARSMAP: &str = "tokenizer.ggml.precompiled_charsmap";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_HF_JSON`.
pub const TOKENIZER_HF_JSON: &str = "tokenizer.huggingface.json";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_RWKV`.
pub const TOKENIZER_RWKV: &str = "tokenizer.rwkv.world";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_CHAT_TEMPLATE`.
pub const TOKENIZER_CHAT_TEMPLATE: &str = "tokenizer.chat_template";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_NORMALIZER_NFC`.
pub const TOKENIZER_NORMALIZER_NFC: &str = "tokenizer.ggml.normalizer.nfc";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_NORMALIZER_LOWERCASE`.
pub const TOKENIZER_NORMALIZER_LOWERCASE: &str = "tokenizer.ggml.normalizer.lowercase";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_NORMALIZER_STRIP_ACCENTS`.
pub const TOKENIZER_NORMALIZER_STRIP_ACCENTS: &str = "tokenizer.ggml.normalizer.strip_accents";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_METASPACE_PREPEND_SCHEME`.
pub const TOKENIZER_METASPACE_PREPEND_SCHEME: &str = "tokenizer.ggml.metaspace.prepend_scheme";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_FIM_PRE_ID`.
pub const TOKENIZER_FIM_PRE_ID: &str = "tokenizer.ggml.fim_pre_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_FIM_SUF_ID`.
pub const TOKENIZER_FIM_SUF_ID: &str = "tokenizer.ggml.fim_suf_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_FIM_MID_ID`.
pub const TOKENIZER_FIM_MID_ID: &str = "tokenizer.ggml.fim_mid_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_FIM_PAD_ID`.
pub const TOKENIZER_FIM_PAD_ID: &str = "tokenizer.ggml.fim_pad_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_FIM_REP_ID`.
pub const TOKENIZER_FIM_REP_ID: &str = "tokenizer.ggml.fim_rep_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_FIM_SEP_ID`.
pub const TOKENIZER_FIM_SEP_ID: &str = "tokenizer.ggml.fim_sep_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_SUPPRESS_TOKENS`.
pub const TOKENIZER_SUPPRESS_TOKENS: &str = "tokenizer.ggml.suppress_tokens";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_PREFIX_ID`.
pub const TOKENIZER_PREFIX_ID: &str = "tokenizer.ggml.prefix_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_SUFFIX_ID`.
pub const TOKENIZER_SUFFIX_ID: &str = "tokenizer.ggml.suffix_token_id";
/// Metadata key from `llama-arch.cpp::LLM_KV_TOKENIZER_MIDDLE_ID`.
pub const TOKENIZER_MIDDLE_ID: &str = "tokenizer.ggml.middle_token_id";
