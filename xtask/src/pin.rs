//! Pinned upstream revisions, kept in sync with `PINS.toml`.
//!
//! `PINS.toml` is the human-readable record; this is the copy the build reads.
//! Bumping either without the other is caught by the hash checks in [`crate::fetch`].

pub const TTSIM_TAG: &str = "v1.10.9";

/// One release asset of the pinned ttsim tag, in both shipped architectures.
pub struct TtsimAsset {
    /// The x86-64 asset, which has no suffix in the release.
    pub name: &'static str,
    pub sha256: &'static str,
    /// The aarch64 asset, named `<base>_aarch64.so` in the same release.
    pub aarch64_name: &'static str,
    pub aarch64_sha256: &'static str,
}

impl TtsimAsset {
    /// This host's asset name. Other architectures keep the x86-64 fallback of
    /// the original fetcher; no release asset exists for them.
    pub fn filename(&self) -> &'static str {
        if cfg!(target_arch = "aarch64") {
            self.aarch64_name
        } else {
            self.name
        }
    }

    /// The digest of [`TtsimAsset::filename`], from the same pin.
    pub fn digest(&self) -> &'static str {
        if cfg!(target_arch = "aarch64") {
            self.aarch64_sha256
        } else {
            self.sha256
        }
    }
}

/// The single-chip asset for this host, for callers that only need its name
/// (the conformance preflight) and cannot depend on `tt-ttsim`.
pub fn ttsim_single_chip_filename() -> &'static str {
    TTSIM_ASSETS[0].filename()
}

/// The simulator builds this repository fetches, all from [`TTSIM_TAG`].
///
/// One tag covers every build, so the single-chip and dual-chip simulators
/// cannot drift apart. `bh_x4` joined for Phase 8's sharding gate; `bh_x32`
/// exists in the same release and is deliberately not pinned until something
/// needs it. Each entry pins one x86-64 and one aarch64 asset; the fetcher and
/// `tt_ttsim`'s default paths select the same one.
pub const TTSIM_ASSETS: &[TtsimAsset] = &[
    TtsimAsset {
        name: "libttsim_bh.so",
        sha256: "e6ed2da11718683738d43f14a0bf4f13285b8621697b3165c1eaa240d36cfad5",
        aarch64_name: "libttsim_bh_aarch64.so",
        aarch64_sha256: "271338d9fc6ea7e476c97792dbd733819174c9ed6e9aae9b05701d40b18c2909",
    },
    TtsimAsset {
        name: "libttsim_bh_x2.so",
        sha256: "e1ffbaf39c7d071a2f64d7072a586da5f9a7bef55907459edbdb185189d23108",
        aarch64_name: "libttsim_bh_x2_aarch64.so",
        aarch64_sha256: "b475280f4dfe3d201c56f29589f82bbe9f5f3395ed28e56e1d50698a28340098",
    },
    TtsimAsset {
        name: "libttsim_bh_x4.so",
        sha256: "942a7a2a210259b77d1c44a7b13ac98fe672aec28d28e4385fcd30f6967756c1",
        aarch64_name: "libttsim_bh_x4_aarch64.so",
        aarch64_sha256: "c21dff75df0596ae94de65c57f09af557941ad3703fe4ba7866b38cf1801d08f",
    },
];

/// The tt-metal commit `BackendConfiguration.md:17` cites for `cfg_defines.h`.
pub const TT_METAL_REV: &str = "81989dcdb8f9b340c932ae7a71a346f4f08703eb";
pub const CFG_DEFINES_SHA256: &str =
    "bc2636abc3ea04e6ca322923e6f2713b242857d021d8ef39b9180a14bcb1a5b8";

/// The ISA specification commit. Fetched and verified by `cargo xtask fetch-spec`.
pub const SPEC_REV: &str = "9471ccb11ff2f86965ea88cc9ea4aa0da29690bd";
/// SHA-256 over the specification files the generator reads — not over the
/// tarball, which GitHub does not promise is byte-stable. See `crate::spec`.
pub const SPEC_CONTENT_SHA256: &str =
    "eb8ee1cb4dbdec770a17e94d81a8e2cbc12c5274a6ff84f5e7c8b8f0adbb02a2";

/// The tt-kmd release whose `ioctl.h` defines the userspace ABI `tt-kmd` binds.
///
/// Chosen to match the driver actually loaded rather than to be current: at this
/// tag the header is byte-identical to `/usr/src/tenstorrent-2.11.0/ioctl.h`, the
/// DKMS source for the running module. A pin that named a newer tag would compile
/// and would be wrong.
pub const TTKMD_TAG: &str = "ttkmd-2.11.0";
pub const TTKMD_IOCTL_SHA256: &str =
    "831031cdb556f3f13597af838535d4ce594b47b63d685e87312db76087fbd4dc";

// `TENSTORRENT_DRIVER_VERSION` deliberately does not appear here. The hash above
// pins what we compiled against; what we are *talking to* is pinned by
// `tt_kmd::PINNED_API_VERSION`, which `Kmd::open` checks against the driver's own
// `GET_DRIVER_INFO` answer, because a matching header is no evidence about the
// module that is loaded. A second copy of the number in this file would be a
// second source of truth for one fact, and the copy nothing asserts is the one
// that silently goes stale.

/// The Burn tag whose `crates/burn-backend-tests/tests/` is the conformance suite
/// `burn-tt-conformance` runs. Fetched and verified by `cargo xtask fetch-burn-tests`.
/// The same release as the `=0.21.0` crates the workspace compiles against.
pub const BURN_TESTS_TAG: &str = "v0.21.0";
/// SHA-256 over every file of the extracted `tests/` tree, not over the tarball,
/// which GitHub does not promise is byte-stable. See `crate::burn_tests`.
pub const BURN_TESTS_CONTENT_SHA256: &str =
    "45c5b2f9c8903944bbfe0af1e31ef929377e2ec5e705000204a57acacfff9d16";

/// One pretrained-weights file of the model ladder (`PINS.toml`, `[weights]`).
/// Fetched by `cargo xtask fetch-weights` into `vendor/weights/<model>/<file>`.
pub struct WeightFile {
    /// The short name `tt-models` and `--model` use.
    pub model: &'static str,
    /// Hugging Face repository.
    pub repo: &'static str,
    /// A commit of that repository, never a branch.
    pub revision: &'static str,
    pub file: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    /// Fetched only by `--model <model>`, never by a bare `fetch-weights`: the multi-gigabyte
    /// checkpoints of the architectures past Llama, which no routine gate reads.
    pub on_request: bool,
}

pub const WEIGHTS_URL: &str = "https://huggingface.co";

pub const WEIGHT_FILES: &[WeightFile] = &[
    WeightFile {
        model: "resnet18",
        repo: "timm/resnet18.a1_in1k",
        revision: "491b427b45c94c7fb0e78b5474cc919aff584bbf",
        file: "model.safetensors",
        bytes: 46_807_446,
        sha256: "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612",
        on_request: false,
    },
    WeightFile {
        model: "vit-tiny",
        repo: "timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        revision: "7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106",
        file: "model.safetensors",
        bytes: 22_883_348,
        sha256: "fecf81b492bd13ee7a5297cb74d1d417aac8bf7e1b7d96aed89c4691984587ed",
        on_request: false,
    },
    WeightFile {
        model: "smollm2-135m",
        repo: "HuggingFaceTB/SmolLM2-135M",
        revision: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        file: "model.safetensors",
        bytes: 269_060_552,
        sha256: "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
        on_request: false,
    },
    WeightFile {
        model: "smollm2-1.7b-instruct",
        repo: "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision: "31b70e2e869a7173562077fd711b654946d38674",
        file: "model.safetensors",
        bytes: 3_422_777_952,
        sha256: "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
        on_request: false,
    },
    // smollm2-1.7b-instruct's tokenizer, chat template and generation config, for serving (`crates/tt-serve`).
    WeightFile {
        model: "smollm2-1.7b-instruct",
        repo: "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision: "31b70e2e869a7173562077fd711b654946d38674",
        file: "tokenizer.json",
        bytes: 2_104_556,
        sha256: "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        on_request: false,
    },
    WeightFile {
        model: "smollm2-1.7b-instruct",
        repo: "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision: "31b70e2e869a7173562077fd711b654946d38674",
        file: "tokenizer_config.json",
        bytes: 3_764,
        sha256: "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
        on_request: false,
    },
    WeightFile {
        model: "smollm2-1.7b-instruct",
        repo: "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision: "31b70e2e869a7173562077fd711b654946d38674",
        file: "generation_config.json",
        bytes: 132,
        sha256: "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
        on_request: false,
    },
    // Qwen3.5-4B: hybrid Gated DeltaNet and gated attention (`tt_models::qwen35`), BF16 on disk.
    WeightFile {
        model: "qwen3.5-4b",
        repo: "Qwen/Qwen3.5-4B",
        revision: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        file: "model.safetensors-00001-of-00002.safetensors",
        bytes: 5_329_398_688,
        sha256: "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
        on_request: true,
    },
    WeightFile {
        model: "qwen3.5-4b",
        repo: "Qwen/Qwen3.5-4B",
        revision: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        file: "model.safetensors-00002-of-00002.safetensors",
        bytes: 3_990_429_408,
        sha256: "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
        on_request: true,
    },
    // qwen3.5-4b's tokenizer, chat template and generation config, for serving (`crates/tt-serve`).
    WeightFile {
        model: "qwen3.5-4b",
        repo: "Qwen/Qwen3.5-4B",
        revision: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        file: "tokenizer.json",
        bytes: 12_807_982,
        sha256: "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        on_request: true,
    },
    WeightFile {
        model: "qwen3.5-4b",
        repo: "Qwen/Qwen3.5-4B",
        revision: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        file: "tokenizer_config.json",
        bytes: 16_710,
        sha256: "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        on_request: true,
    },
    // NVIDIA-Nemotron-3.5-Bolt-E4B: Gemma 4 E4B's text model (`tt_models::gemma4`), BF16 on disk.
    // The checkpoint's second file, `model-frozen-shared-kv.safetensors`, holds only the key/value
    // projections of the layers that share another layer's keys and values, which nothing reads.
    WeightFile {
        model: "nemotron-3.5-bolt-e4b",
        repo: "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        revision: "49843eed8db1f1c616c47af75cfd36e07aec0667",
        file: "model-00001-of-00001.safetensors",
        bytes: 15_882_494_698,
        sha256: "15006dbbfc99dbde9cc3fb5742b08976837b6ddc9db05b1ceb8b223de8cfc520",
        on_request: true,
    },
    // MOSS-Image-Base: a Qwen3.5 text encoder, a diffusion transformer and the FLUX.2 VAE
    // (`tt_models::moss_image`), each in its subdirectory of the repository.
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "text_encoder/model-00001-of-00004.safetensors",
        bytes: 4_973_910_744,
        sha256: "abfaa3d3a8612508c85ee8f6da9c734b862f10298b903765c4ad384177c32b0b",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "text_encoder/model-00002-of-00004.safetensors",
        bytes: 4_988_364_288,
        sha256: "9112637fa6bf4d07bafd6ae268852b18d3d0c1242f4ee901c5579006e5bd4894",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "text_encoder/model-00003-of-00004.safetensors",
        bytes: 4_954_202_112,
        sha256: "956f1ef51d0cfe610b0d22987c0b7821c36e3ce228abceccef523518bcf079dc",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "text_encoder/model-00004-of-00004.safetensors",
        bytes: 1_869_001_848,
        sha256: "9e21d20e8adde88c3e0b65d4a0d251f143d98ee9d52db36b4348361091e4e208",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
        bytes: 4_991_978_016,
        sha256: "ae085fba123b6df67daf90aa9698fadee60c73e45bcaf3f3043d15f34e7a1804",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
        bytes: 4_983_137_016,
        sha256: "806e876d80c7fba560663a3a95580e6c7033da3f9ea3c52765245ef0e1818f75",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
        bytes: 189_549_184,
        sha256: "5f319b72c40324294007c270d78112425627b537fcd8769b3c00f9f070e506a9",
        on_request: true,
    },
    WeightFile {
        model: "moss-image-base",
        repo: "OpenMOSS-Team/MOSS-Image-Base",
        revision: "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
        file: "vae/diffusion_pytorch_model.safetensors",
        bytes: 249_521_372,
        sha256: "c3bdf94dc67ec69b30ea9fe1fa8340085679cae64d019f7c7e4a9921f1a7f17a",
        on_request: true,
    },
    // Inkling 2 Mini: a looped mixture-of-experts decoder (`tt_models::inkling`), NVFP4 and MXFP8
    // experts, the rest BF16 and F32.
    WeightFile {
        model: "inkling-2-mini",
        repo: "thinkingmachines/Inkling-2-Mini",
        revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        file: "model-00001-of-00001.safetensors",
        bytes: 19_526_019_168,
        sha256: "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
        on_request: true,
    },
    // Its DSpark draft (`tt_models::inkling_dspark`): three dense layers reading the target's states,
    // for speculative decoding. crates/tt-models/src/inkling/README.md.
    WeightFile {
        model: "inkling-2-mini",
        repo: "thinkingmachines/Inkling-2-Mini",
        revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        file: "mtp.safetensors",
        bytes: 635_801_416,
        sha256: "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
        on_request: true,
    },
    // inkling-2-mini's tokenizer, chat template and generation config, for serving (`crates/tt-serve`).
    WeightFile {
        model: "inkling-2-mini",
        repo: "thinkingmachines/Inkling-2-Mini",
        revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        file: "tokenizer.json",
        bytes: 26_178_678,
        sha256: "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        on_request: true,
    },
    WeightFile {
        model: "inkling-2-mini",
        repo: "thinkingmachines/Inkling-2-Mini",
        revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        file: "tokenizer_config.json",
        bytes: 13_235,
        sha256: "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
        on_request: true,
    },
    WeightFile {
        model: "inkling-2-mini",
        repo: "thinkingmachines/Inkling-2-Mini",
        revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        file: "chat_template.jinja",
        bytes: 6_868,
        sha256: "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
        on_request: true,
    },
    WeightFile {
        model: "inkling-2-mini",
        repo: "thinkingmachines/Inkling-2-Mini",
        revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        file: "generation_config.json",
        bytes: 98,
        sha256: "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
        on_request: true,
    },
    // Qwen4-35B-A3B, Qwen's FP8 release: E4M3 with [128,128] block scales where quantized, BF16
    // elsewhere. The n-gram table stays on the host SSD (ADR 0007). crates/tt-models/src/qwen4/README.md.
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00001-of-00033.safetensors",
        bytes: 1_920_045_114,
        sha256: "590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00002-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "1b259768572b67f4d552398fd02d9392c6b97541473bcac720cdfd80357d8a0d",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00003-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "7232efe5ad1b509f5395b4161fb53de238432e35c72b0e97ff441ccac0840053",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00004-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "4edb8b804706f1c2c079846688cdeb317cbd71517e5f66626a48f4e31899f3ca",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00005-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "2f7cf2fbc45bb3a070e7a1fe06d351485a2ce24078a211986a6af3b68989aa1b",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00006-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "65b02d642526b9c88498b226e6fe268ad28013e8885ed325847d1e49e758376d",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00007-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "14c77631d60cf2bbcf18de77ed508943194b52a5653a3f1777d02fce7002f95f",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00008-of-00033.safetensors",
        bytes: 1_920_044_992,
        sha256: "0c1f67f91b7427f3302d025fb83e82e06664c39dec09d894b2ac0014b78611a3",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00009-of-00033.safetensors",
        bytes: 1_920_045_000,
        sha256: "f4e6292823969e6255073f9d4512ee1b9730ccf5514c1bbafc4beab2f39dbba6",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00010-of-00033.safetensors",
        bytes: 1_920_045_000,
        sha256: "25bca5d4e2298594af8968bea60b4ca6031c2d7f97aafb47b41636114c349d8d",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00011-of-00033.safetensors",
        bytes: 1_841_239_424,
        sha256: "dcf8a4a0de7b8ec037346419730efa457c6c9af816e0e1b7793c3e2f3612e3f8",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00012-of-00033.safetensors",
        bytes: 1_880_020_064,
        sha256: "0fe1c383327a46b88fb6d5b575b625a9bf25de4186c2944186655846d6c4eef0",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00013-of-00033.safetensors",
        bytes: 1_611_445_048,
        sha256: "1ccd75d58b0acbbcd293bf880ff22cd9410a2af8ae8cd0c3d7e506f57b085d8c",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00014-of-00033.safetensors",
        bytes: 1_611_445_048,
        sha256: "7fedd361d91743099116970af1618aed011337eab391bc9ea4910cb3a485fee5",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00015-of-00033.safetensors",
        bytes: 1_611_445_048,
        sha256: "1f701e139138ea97f8d78224f15a4238906cc8bdff7a636cf98e41159eabe6cb",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00016-of-00033.safetensors",
        bytes: 1_611_446_584,
        sha256: "994f5895c63e83e04094fe0d1de00d1952c5d9fcf1ed6a0aa8e2456e54868027",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00017-of-00033.safetensors",
        bytes: 1_611_513_792,
        sha256: "e18e5f4039ec4a64fa876679544cddde10a9391a229a42c3f49b73f7e825d5cf",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00018-of-00033.safetensors",
        bytes: 1_611_448_120,
        sha256: "c8064280afc7f6f5db62a0b440fab295143bbb733206c70c0fdcc9ba03f34d25",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00019-of-00033.safetensors",
        bytes: 1_628_225_560,
        sha256: "2638b74dec33c509cc40747582221690321afc7a137ad73e23e6b603033745da",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00020-of-00033.safetensors",
        bytes: 1_613_611_120,
        sha256: "a7a852d73d7f667ec5dc8134e905aefc481bcaf37c59be99cc637cd76f5a1274",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00021-of-00033.safetensors",
        bytes: 1_615_642_608,
        sha256: "b274bbd769a5336ae1d0349429d559f5d3856359be3bded0ae24b6801f055fb2",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00022-of-00033.safetensors",
        bytes: 1_611_448_120,
        sha256: "4688193b50b7c161d9eec8c54517f7daa780efce5e55b6d91b2943bc430de7f4",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00023-of-00033.safetensors",
        bytes: 1_611_464_648,
        sha256: "c0b41f8fdcea2908d02fb919d16251b13c7a8cb8e9ed0b474a5ec5dcf855f596",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00024-of-00033.safetensors",
        bytes: 1_611_448_120,
        sha256: "0f751896eeb14d9a1d2b1d5e06d5bcff6286ac2dd9c42c6f19a53184c0d1b1ab",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00025-of-00033.safetensors",
        bytes: 1_612_496_832,
        sha256: "1fcc83952a05816836530bce4eb7157a4205b88bb6f98a115b2b92c5ace8c9b9",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00026-of-00033.safetensors",
        bytes: 1_611_448_120,
        sha256: "eea002917b42fc5943672758014f188b0367834ae89e05c25703580045292891",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00027-of-00033.safetensors",
        bytes: 1_682_752_024,
        sha256: "99c8abd88da7007b948b3f247c7376b1fb57caf6cb2c6a47ccb68589f5820180",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00028-of-00033.safetensors",
        bytes: 1_613_545_432,
        sha256: "90df3470c7652c5e9afd5a9b31df9dc249fd0d5e08314d50fde5f8bda69f81f5",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00029-of-00033.safetensors",
        bytes: 1_611_513_808,
        sha256: "fb4b395a1b844972323c5d23963643b5a014373f0ed5ebe0f958e6bfdd0900f5",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00030-of-00033.safetensors",
        bytes: 1_611_464_648,
        sha256: "056888b2ef57e7e69a7ca0af343189f766272c7984835fb486ba40edae4ffe92",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00031-of-00033.safetensors",
        bytes: 2_380_878_184,
        sha256: "6385e3652e9c88b27815a6691cbae6fec1050d811df4241acfd972b3f8a62b13",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00032-of-00033.safetensors",
        bytes: 3_983_573_400,
        sha256: "7ad456cde15e2595153a58985c5fc7adc7173f0d848b1b80d83d8cb65d4c82b7",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "model-00033-of-00033.safetensors",
        bytes: 1_775_814_456,
        sha256: "bce1b59b7063c104c42f02f646120f041233cf26f05ecaf59ad9e7207a96cc4c",
        on_request: true,
    },
    // qwen4-35b-a3b's tokenizer and chat template as files (the checkpoint's own are Python code),
    // for serving (`crates/tt-serve`).
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "tokenizer-compat/tokenizer.json",
        bytes: 13_305_274,
        sha256: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "tokenizer-compat/tokenizer_config.json",
        bytes: 8_645,
        sha256: "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
        on_request: true,
    },
    WeightFile {
        model: "qwen4-35b-a3b",
        repo: "Qwen/Qwen4-35B-A3B-FP8",
        revision: "4d35041fcd017a5608bd83bb65388757919d029c",
        file: "tokenizer-compat/chat_template.jinja",
        bytes: 11_897,
        sha256: "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
        on_request: true,
    },
    // Muse Glimmer 1.5 (30B), Meta's BF16 release: a dense decoder of local and global attention with
    // an output gate (`tt_models::glimmer`, crates/tt-models/src/glimmer/README.md). The vision tower shares the
    // last shard and is not read.
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00001-of-00012.safetensors",
        bytes: 2_689_663_104,
        sha256: "92cbecd24438599fc8600ded73eb185ed89abc1dc4fb92d8613cbc9ae98bdcb9",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00002-of-00012.safetensors",
        bytes: 5_157_085_800,
        sha256: "ad167f48c44a5a82a9e4202f9ec31aa5f6f8a98c8a786f660bfc99e717a2b044",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00003-of-00012.safetensors",
        bytes: 5_275_714_584,
        sha256: "5adc0fc5668e126c84e222d1b317d7a1a4000bc1c25a2b5d70a96d51574a5cdf",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00004-of-00012.safetensors",
        bytes: 5_105_266_576,
        sha256: "eacf17a529b17c5ebfd9b5c7b9811970406bb9b7aace5cc0527de08dbca06223",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00005-of-00012.safetensors",
        bytes: 5_105_266_600,
        sha256: "d8b455f4ab64a11e553226bdfd093a595c17c7c882a02e2de98601aa6d152e39",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00006-of-00012.safetensors",
        bytes: 5_275_714_656,
        sha256: "c3e1a6c1c05831d0a19ecf19bac071d87937295b3c6cd0cdb46a283ca809d5e8",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00007-of-00012.safetensors",
        bytes: 5_105_266_600,
        sha256: "cb1b66d828c1e299b1726532997c6b18efcb9aeeb449c58ad6e1560559a48ee8",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00008-of-00012.safetensors",
        bytes: 5_105_266_600,
        sha256: "6439f7f1a08e990aeecea3b52ae5e90d6ee3e3d55a97d46f0a10272dfa904fdf",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00009-of-00012.safetensors",
        bytes: 5_275_714_656,
        sha256: "33a78917ab1bc81f583bf663fb4f2c70f05b0159f75134b27c43bf3dd75bbdd7",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00010-of-00012.safetensors",
        bytes: 5_105_266_600,
        sha256: "e894e20ca66d8c5af47f05e52884ce558fae2b165b73d3b7734a72794e78af34",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00011-of-00012.safetensors",
        bytes: 5_105_266_600,
        sha256: "97d7399778057b6d313c45b1603c43e6ca27cdc3259c0496c136d56f56557105",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "model-00012-of-00012.safetensors",
        bytes: 5_247_940_376,
        sha256: "afabe749552c201b438c6a9a8d2fddfb5a7cddee03195f4907df1b6ed2eeb43a",
        on_request: true,
    },
    // muse-glimmer-1.5's tokenizer, chat template and generation config, for serving (`crates/tt-serve`).
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "tokenizer.json",
        bytes: 28_129_897,
        sha256: "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "tokenizer_config.json",
        bytes: 79_967,
        sha256: "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "chat_template.jinja",
        bytes: 17_034,
        sha256: "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
        on_request: true,
    },
    WeightFile {
        model: "muse-glimmer-1.5",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        file: "generation_config.json",
        bytes: 178,
        sha256: "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9",
        on_request: true,
    },
    // muse-glimmer-1.5's DFlash-2 drafter, BF16, without an embedding or a head of its own
    // (`tt_models::glimmer::dflash`, crates/tt-models/src/glimmer/README.md).
    WeightFile {
        model: "muse-glimmer-1.5-assistant",
        repo: "meta-models/Muse-Glimmer-1.5-30B-assistant",
        revision: "f8417c127ef82fd30337acd210ea2a89c9f9f65c",
        file: "model.safetensors",
        bytes: 5_544_328_424,
        sha256: "8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa",
        on_request: true,
    },
];

/// One pinned test image of the model ladder (`PINS.toml`, `[[weights.images]]`), fetched by
/// `cargo xtask fetch-weights --model images` into `vendor/weights/images/<name>`.
pub struct ImageFile {
    pub name: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

pub const IMAGE_FILES: &[ImageFile] = &[
    ImageFile {
        name: "cats.jpg",
        url: "http://images.cocodataset.org/val2017/000000039769.jpg",
        bytes: 173_131,
        sha256: "dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e",
    },
    ImageFile {
        name: "dog.jpg",
        url: "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
        bytes: 661_378,
        sha256: "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a",
    },
    ImageFile {
        name: "bear.jpg",
        url: "http://images.cocodataset.org/val2017/000000000285.jpg",
        bytes: 335_861,
        sha256: "f3a2974ce3686332609124c70e3e6a2e3aca43fccf1cd1bd7c5c03820977f57d",
    },
    ImageFile {
        name: "living_room.jpg",
        url: "http://images.cocodataset.org/val2017/000000000139.jpg",
        bytes: 161_811,
        sha256: "ffe0f0cec3b2e27aab1967229cdf0a0d7751dcdd5800322f0b8ac0dffb3b8a8d",
    },
    ImageFile {
        name: "bedroom.jpg",
        url: "http://images.cocodataset.org/val2017/000000000632.jpg",
        bytes: 155_667,
        sha256: "a4cd7f45ac1ce27eaafb254b23af7c0b18a064be08870ceaaf03b2147f2ce550",
    },
];

/// MNIST, for the Phase 7 training gate. Fetched by `cargo xtask fetch-mnist`
/// from the Google CVDF mirror (the original host is unreliable), verified
/// against both the published `.gz` hash and the decompressed IDX file's.
pub struct MnistFile {
    pub name: &'static str,
    pub gz_sha256: &'static str,
    pub sha256: &'static str,
}

pub const MNIST_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist";

pub const MNIST_FILES: &[MnistFile] = &[
    MnistFile {
        name: "train-images-idx3-ubyte",
        gz_sha256: "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        sha256: "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    },
    MnistFile {
        name: "train-labels-idx1-ubyte",
        gz_sha256: "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        sha256: "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    },
    MnistFile {
        name: "t10k-images-idx3-ubyte",
        gz_sha256: "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        sha256: "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    },
    MnistFile {
        name: "t10k-labels-idx1-ubyte",
        gz_sha256: "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        sha256: "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttsim_pins_name_both_architectures() {
        for asset in TTSIM_ASSETS {
            assert_eq!(
                asset.aarch64_name,
                asset.name.replace(".so", "_aarch64.so"),
                "aarch64 asset must be the release's suffixed twin"
            );
            for digest in [asset.sha256, asset.aarch64_sha256] {
                assert_eq!(digest.len(), 64, "{digest} is not a SHA-256 digest");
                assert!(
                    digest.bytes().all(|b| b.is_ascii_hexdigit()),
                    "{digest} is not a SHA-256 digest"
                );
            }
        }
    }
}
