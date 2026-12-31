/// Values from ggml.h::ggml_op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum Op {
    /// GGML_OP_NONE.
    NONE = 0,
    /// GGML_OP_DUP.
    DUP = 1,
    /// GGML_OP_ADD.
    ADD = 2,
    /// GGML_OP_ADD_ID.
    ADD_ID = 3,
    /// GGML_OP_ACC.
    ACC = 4,
    /// GGML_OP_SUB.
    SUB = 5,
    /// GGML_OP_MUL.
    MUL = 6,
    /// GGML_OP_DIV.
    DIV = 7,
    /// GGML_OP_SQR.
    SQR = 8,
    /// GGML_OP_SQRT.
    SQRT = 9,
    /// GGML_OP_LOG.
    LOG = 10,
    /// GGML_OP_SIN.
    SIN = 11,
    /// GGML_OP_COS.
    COS = 12,
    /// GGML_OP_SUM.
    SUM = 13,
    /// GGML_OP_SUM_ROWS.
    SUM_ROWS = 14,
    /// GGML_OP_CUMSUM.
    CUMSUM = 15,
    /// GGML_OP_MEAN.
    MEAN = 16,
    /// GGML_OP_ARGMAX.
    ARGMAX = 17,
    /// GGML_OP_COUNT_EQUAL.
    COUNT_EQUAL = 18,
    /// GGML_OP_REPEAT.
    REPEAT = 19,
    /// GGML_OP_REPEAT_BACK.
    REPEAT_BACK = 20,
    /// GGML_OP_CONCAT.
    CONCAT = 21,
    /// GGML_OP_SILU_BACK.
    SILU_BACK = 22,
    /// GGML_OP_NORM.
    NORM = 23,
    /// GGML_OP_RMS_NORM.
    RMS_NORM = 24,
    /// GGML_OP_RMS_NORM_BACK.
    RMS_NORM_BACK = 25,
    /// GGML_OP_GROUP_NORM.
    GROUP_NORM = 26,
    /// GGML_OP_L2_NORM.
    L2_NORM = 27,
    /// GGML_OP_MUL_MAT.
    MUL_MAT = 28,
    /// GGML_OP_MUL_MAT_ID.
    MUL_MAT_ID = 29,
    /// GGML_OP_OUT_PROD.
    OUT_PROD = 30,
    /// GGML_OP_SCALE.
    SCALE = 31,
    /// GGML_OP_SET.
    SET = 32,
    /// GGML_OP_CPY.
    CPY = 33,
    /// GGML_OP_CONT.
    CONT = 34,
    /// GGML_OP_RESHAPE.
    RESHAPE = 35,
    /// GGML_OP_VIEW.
    VIEW = 36,
    /// GGML_OP_PERMUTE.
    PERMUTE = 37,
    /// GGML_OP_TRANSPOSE.
    TRANSPOSE = 38,
    /// GGML_OP_GET_ROWS.
    GET_ROWS = 39,
    /// GGML_OP_GET_ROWS_BACK.
    GET_ROWS_BACK = 40,
    /// GGML_OP_SET_ROWS.
    SET_ROWS = 41,
    /// GGML_OP_DIAG.
    DIAG = 42,
    /// GGML_OP_SOFT_MAX.
    SOFT_MAX = 43,
    /// GGML_OP_SOFT_MAX_BACK.
    SOFT_MAX_BACK = 44,
    /// GGML_OP_ROPE.
    ROPE = 45,
    /// GGML_OP_ROPE_BACK.
    ROPE_BACK = 46,
    /// GGML_OP_CLAMP.
    CLAMP = 47,
    /// GGML_OP_CONV_TRANSPOSE_1D.
    CONV_TRANSPOSE_1D = 48,
    /// GGML_OP_IM2COL.
    IM2COL = 49,
    /// GGML_OP_IM2COL_BACK.
    IM2COL_BACK = 50,
    /// GGML_OP_IM2COL_3D.
    IM2COL_3D = 51,
    /// GGML_OP_COL2IM_1D.
    COL2IM_1D = 52,
    /// GGML_OP_CONV_2D.
    CONV_2D = 53,
    /// GGML_OP_CONV_3D.
    CONV_3D = 54,
    /// GGML_OP_CONV_2D_DW.
    CONV_2D_DW = 55,
    /// GGML_OP_CONV_TRANSPOSE_2D.
    CONV_TRANSPOSE_2D = 56,
    /// GGML_OP_POOL_1D.
    POOL_1D = 57,
    /// GGML_OP_POOL_2D.
    POOL_2D = 58,
    /// GGML_OP_POOL_2D_BACK.
    POOL_2D_BACK = 59,
    /// GGML_OP_UPSCALE.
    UPSCALE = 60,
    /// GGML_OP_PAD.
    PAD = 61,
    /// GGML_OP_PAD_REFLECT_1D.
    PAD_REFLECT_1D = 62,
    /// GGML_OP_ROLL.
    ROLL = 63,
    /// GGML_OP_ARANGE.
    ARANGE = 64,
    /// GGML_OP_TIMESTEP_EMBEDDING.
    TIMESTEP_EMBEDDING = 65,
    /// GGML_OP_ARGSORT.
    ARGSORT = 66,
    /// GGML_OP_TOP_K.
    TOP_K = 67,
    /// GGML_OP_LEAKY_RELU.
    LEAKY_RELU = 68,
    /// GGML_OP_TRI.
    TRI = 69,
    /// GGML_OP_FILL.
    FILL = 70,
    /// GGML_OP_FLASH_ATTN_EXT.
    FLASH_ATTN_EXT = 71,
    /// GGML_OP_FLASH_ATTN_BACK.
    FLASH_ATTN_BACK = 72,
    /// GGML_OP_SSM_CONV.
    SSM_CONV = 73,
    /// GGML_OP_SSM_SCAN.
    SSM_SCAN = 74,
    /// GGML_OP_WIN_PART.
    WIN_PART = 75,
    /// GGML_OP_WIN_UNPART.
    WIN_UNPART = 76,
    /// GGML_OP_GET_REL_POS.
    GET_REL_POS = 77,
    /// GGML_OP_ADD_REL_POS.
    ADD_REL_POS = 78,
    /// GGML_OP_RWKV_WKV6.
    RWKV_WKV6 = 79,
    /// GGML_OP_GATED_LINEAR_ATTN.
    GATED_LINEAR_ATTN = 80,
    /// GGML_OP_RWKV_WKV7.
    RWKV_WKV7 = 81,
    /// GGML_OP_SOLVE_TRI.
    SOLVE_TRI = 82,
    /// GGML_OP_GATED_DELTA_NET.
    GATED_DELTA_NET = 83,
    /// GGML_OP_LIGHTNING_INDEXER.
    LIGHTNING_INDEXER = 84,
    /// GGML_OP_DSV4_HC_COMB.
    DSV4_HC_COMB = 85,
    /// GGML_OP_DSV4_HC_PRE.
    DSV4_HC_PRE = 86,
    /// GGML_OP_DSV4_HC_POST.
    DSV4_HC_POST = 87,
    /// GGML_OP_TOP_K_MASK.
    TOP_K_MASK = 88,
    /// GGML_OP_UNARY.
    UNARY = 89,
    /// GGML_OP_MAP_CUSTOM1.
    MAP_CUSTOM1 = 90,
    /// GGML_OP_MAP_CUSTOM2.
    MAP_CUSTOM2 = 91,
    /// GGML_OP_MAP_CUSTOM3.
    MAP_CUSTOM3 = 92,
    /// GGML_OP_CUSTOM.
    CUSTOM = 93,
    /// GGML_OP_CROSS_ENTROPY_LOSS.
    CROSS_ENTROPY_LOSS = 94,
    /// GGML_OP_CROSS_ENTROPY_LOSS_BACK.
    CROSS_ENTROPY_LOSS_BACK = 95,
    /// GGML_OP_OPT_STEP_ADAMW.
    OPT_STEP_ADAMW = 96,
    /// GGML_OP_OPT_STEP_SGD.
    OPT_STEP_SGD = 97,
    /// GGML_OP_GLU.
    GLU = 98,
    /// GGML_OP_SLEEP.
    SLEEP = 99,
    /// GGML_OP_SIGMOID_BACK.
    SIGMOID_BACK = 100,
}
/// Values from ggml.h::ggml_type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum Type {
    /// GGML_TYPE_F32.
    F32 = 0,
    /// GGML_TYPE_F16.
    F16 = 1,
    /// GGML_TYPE_Q4_0.
    Q4_0 = 2,
    /// GGML_TYPE_Q4_1.
    Q4_1 = 3,
    /// GGML_TYPE_Q5_0.
    Q5_0 = 6,
    /// GGML_TYPE_Q5_1.
    Q5_1 = 7,
    /// GGML_TYPE_Q8_0.
    Q8_0 = 8,
    /// GGML_TYPE_Q8_1.
    Q8_1 = 9,
    /// GGML_TYPE_Q2_K.
    Q2_K = 10,
    /// GGML_TYPE_Q3_K.
    Q3_K = 11,
    /// GGML_TYPE_Q4_K.
    Q4_K = 12,
    /// GGML_TYPE_Q5_K.
    Q5_K = 13,
    /// GGML_TYPE_Q6_K.
    Q6_K = 14,
    /// GGML_TYPE_Q8_K.
    Q8_K = 15,
    /// GGML_TYPE_IQ2_XXS.
    IQ2_XXS = 16,
    /// GGML_TYPE_IQ2_XS.
    IQ2_XS = 17,
    /// GGML_TYPE_IQ3_XXS.
    IQ3_XXS = 18,
    /// GGML_TYPE_IQ1_S.
    IQ1_S = 19,
    /// GGML_TYPE_IQ4_NL.
    IQ4_NL = 20,
    /// GGML_TYPE_IQ3_S.
    IQ3_S = 21,
    /// GGML_TYPE_IQ2_S.
    IQ2_S = 22,
    /// GGML_TYPE_IQ4_XS.
    IQ4_XS = 23,
    /// GGML_TYPE_I8.
    I8 = 24,
    /// GGML_TYPE_I16.
    I16 = 25,
    /// GGML_TYPE_I32.
    I32 = 26,
    /// GGML_TYPE_I64.
    I64 = 27,
    /// GGML_TYPE_F64.
    F64 = 28,
    /// GGML_TYPE_IQ1_M.
    IQ1_M = 29,
    /// GGML_TYPE_BF16.
    BF16 = 30,
    /// GGML_TYPE_TQ1_0.
    TQ1_0 = 34,
    /// GGML_TYPE_TQ2_0.
    TQ2_0 = 35,
    /// GGML_TYPE_MXFP4.
    MXFP4 = 39,
    /// GGML_TYPE_NVFP4.
    NVFP4 = 40,
    /// GGML_TYPE_Q1_0.
    Q1_0 = 41,
    /// GGML_TYPE_Q2_0.
    Q2_0 = 42,
    /// GGML_TYPE_F8_E4M3.
    F8_E4M3 = 43,
    /// GGML_TYPE_PTQ1_0.
    PTQ1_0 = 143,
}
impl TryFrom<u32> for Type {
    type Error = std::io::Error;
    fn try_from(id: u32) -> Result<Self, Self::Error> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            39 => Ok(Self::MXFP4),
            40 => Ok(Self::NVFP4),
            41 => Ok(Self::Q1_0),
            42 => Ok(Self::Q2_0),
            43 => Ok(Self::F8_E4M3),
            143 => Ok(Self::PTQ1_0),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("removed or unknown ggml_type {id}"),
            )),
        }
    }
}
impl Type {
    /// Values per block and bytes per block from ggml.c::type_traits.
    pub fn layout(self) -> (u64, u64) {
        match self {
            Self::Q1_0 => (128, 18),
            Self::Q2_0 => (64, 18),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::MXFP4 => (32, 17),
            Self::NVFP4 => (64, 36),
            Self::Q2_K => (256, 84),
            Self::Q3_K => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::IQ2_XXS => (256, 66),
            Self::IQ2_XS => (256, 74),
            Self::IQ3_XXS => (256, 98),
            Self::IQ3_S => (256, 110),
            Self::IQ2_S => (256, 82),
            Self::IQ1_S => (256, 50),
            Self::IQ1_M => (256, 56),
            Self::IQ4_NL => (32, 18),
            Self::IQ4_XS => (256, 136),
            Self::Q8_K => (256, 292),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::PTQ1_0 => (128, 28),
            Self::F32 | Self::I32 => (1, 4),
            Self::I8 | Self::F8_E4M3 => (1, 1),
            Self::F16 | Self::BF16 | Self::I16 => (1, 2),
            Self::F64 | Self::I64 => (1, 8),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layouts() {
        let mut count = 0;
        for id in 0..=144 {
            let ty = Type::try_from(id);
            if matches!(id,4|5|31..=33|36..=38|44..=142|144) {
                assert!(ty.is_err());
                continue;
            }
            let ty = ty.unwrap();
            assert_eq!(ty as u32, id);
            let (n, b) = ty.layout();
            assert!(n.is_power_of_two() && b > 0);
            count += 1;
        }
        assert_eq!(count, 37);
        assert_eq!(Type::PTQ1_0.layout(), (128, 28));
        assert_eq!(Type::IQ3_S.layout(), (256, 110));
    }
}
