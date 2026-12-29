//! Generate native dispatch and explicit unsupported methods from Burn's
//! pinned operation traits. Composed defaults remain Burn's implementations.
//! No reference backend is consulted by this generator.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::util::{rustfmt, workspace_root};

mod parse;
mod render;

pub use parse::{parse_trait, Method};
pub use render::render;

/// The pinned version; `Cargo.toml` pins the crate with `=`.
pub const BURN_VERSION: &str = "0.21.0";

/// The op traits `Backend` requires, and the file under `src/backend/` each
/// lives in.
const TRAITS: &[(&str, &str)] = &[
    ("FloatTensorOps", "ops/tensor.rs"),
    ("IntTensorOps", "ops/int_tensor.rs"),
    ("BoolTensorOps", "ops/bool_tensor.rs"),
    ("ModuleOps", "ops/modules/base.rs"),
    ("ActivationOps", "ops/activation.rs"),
    ("QTensorOps", "ops/qtensor.rs"),
    ("TransactionOps", "ops/transaction.rs"),
];

/// The override list: every method implemented by hand in `burn-tt/src/ops.rs`.
pub fn overridden() -> &'static [(&'static str, &'static [&'static str])] {
    OVERRIDDEN
}

/// The names `overridden` lists for one trait.
pub(crate) fn hand_methods<'a>(overridden: &[(&str, &'a [&'a str])], tr: &str) -> Vec<&'a str> {
    overridden
        .iter()
        .filter(|(t, _)| *t == tr)
        .flat_map(|(_, names)| names.iter().copied())
        .collect()
}

/// Methods implemented by hand in `burn-tt/src/ops.rs`, by trait: the ones that
/// run on the device, the ones that say which device a tensor is on or move it,
/// and the ones returning futures.
pub const OVERRIDDEN: &[(&str, &[&str])] = &[
    (
        "FloatTensorOps",
        &[
            "float_from_data",
            "float_empty",
            "float_random",
            "float_expand",
            "float_matmul",
            "float_add",
            "float_sub",
            "float_mul",
            "float_mul_scalar",
            "float_add_scalar",
            "float_sub_scalar",
            "float_div",
            "float_div_scalar",
            "float_recip",
            "float_exp",
            "float_log",
            "float_cumsum",
            "float_cumprod",
            "float_prod",
            "float_prod_dim",
            "float_sum",
            "float_mean",
            "float_sum_dim",
            "float_mean_dim",
            "float_gather",
            "float_scatter_add",
            "float_select",
            "float_select_add",
            "float_max_dim",
            "float_argmax",
            "float_argmin",
            "float_permute",
            "float_reshape",
            "float_slice",
            "float_slice_assign",
            "float_cat",
            "float_repeat_dim",
            "float_unfold",
            "float_grid_sample_2d",
            "float_flip",
            "float_swap_dims",
            "float_transpose",
            "float_device",
            "float_to_device",
            "float_into_data",
            "float_neg",
            "float_abs",
            "float_sign",
            "float_clamp",
            "float_clamp_min",
            "float_clamp_max",
            "float_equal",
            "float_not_equal",
            "float_greater",
            "float_greater_equal",
            "float_lower",
            "float_lower_equal",
            "float_equal_elem",
            "float_not_equal_elem",
            "float_greater_elem",
            "float_greater_equal_elem",
            "float_lower_elem",
            "float_lower_equal_elem",
            "float_is_nan",
            "float_is_inf",
            "float_mask_fill",
            "float_mask_where",
            "float_round",
            "float_floor",
            "float_ceil",
            "float_trunc",
            "float_into_int",
            "float_cast",
            "float_sqrt",
            "float_log1p",
            "float_powf",
            "float_powi",
            "float_powf_scalar",
            "float_powf_scalar_impl",
            "float_powi_scalar",
            "float_tanh",
            "float_erf",
            "float_sinh",
            "float_cosh",
            "float_asinh",
            "float_acosh",
            "float_atanh",
            "float_sin",
            "float_cos",
            "float_tan",
            "float_atan",
            "float_atan2",
            "float_asin",
            "float_acos",
            "float_gather_nd",
            "float_scatter_nd",
            "float_cross",
            "float_cummin",
            "float_cummax",
            "float_remainder",
            "float_remainder_scalar",
            "float_sort",
            "float_sort_with_indices",
            "float_argsort",
            "float_argtopk",
            "float_topk",
        ],
    ),
    (
        "IntTensorOps",
        &[
            "int_add",
            "int_sub",
            "int_mul",
            "int_div",
            "int_div_scalar",
            "int_remainder",
            "int_remainder_scalar",
            "int_sum",
            "int_sum_dim",
            "int_mean_dim",
            "int_prod",
            "int_prod_dim",
            "int_min_dim",
            "int_max_dim",
            "bitwise_and",
            "bitwise_or",
            "bitwise_xor",
            "bitwise_left_shift",
            "bitwise_right_shift",
            "int_add_scalar",
            "int_sub_scalar",
            "int_mul_scalar",
            "bitwise_and_scalar",
            "bitwise_or_scalar",
            "bitwise_xor_scalar",
            "bitwise_left_shift_scalar",
            "bitwise_right_shift_scalar",
            "bitwise_not",
            "int_equal",
            "int_equal_elem",
            "int_greater",
            "int_greater_elem",
            "int_greater_equal",
            "int_greater_equal_elem",
            "int_lower",
            "int_lower_elem",
            "int_lower_equal",
            "int_lower_equal_elem",
            "int_from_data",
            "int_empty",
            "int_random",
            "int_device",
            "int_to_device",
            "int_into_data",
            "int_into_float",
            "int_expand",
            "int_reshape",
            "int_slice",
            "int_slice_assign",
            "int_cat",
            "int_repeat_dim",
            "int_gather",
            "int_scatter_add",
            "int_select_add",
            "int_select",
            "int_swap_dims",
            "int_transpose",
            "int_abs",
            "int_cast",
            "int_flip",
            "int_mask_fill",
            "int_mask_where",
            "int_permute",
            "int_unfold",
            "int_gather_nd",
            "int_scatter_nd",
            "int_matmul",
            "int_cumsum",
            "int_cumprod",
            "int_cummin",
            "int_cummax",
            "int_argmax",
            "int_argmin",
            "int_sort",
            "int_sort_with_indices",
            "int_argsort",
            "int_argtopk",
            "int_topk",
        ],
    ),
    (
        "BoolTensorOps",
        &[
            "bool_from_data",
            "bool_empty",
            "bool_zeros",
            "bool_ones",
            "bool_device",
            "bool_to_device",
            "bool_into_data",
            "bool_argwhere",
            "bool_reshape",
            "bool_slice",
            "bool_slice_assign",
            "bool_cat",
            "bool_repeat_dim",
            "bool_gather",
            "bool_scatter_or",
            "bool_select_or",
            "bool_select",
            "bool_swap_dims",
            "bool_transpose",
            "bool_not",
            "bool_and",
            "bool_or",
            "bool_xor",
            "bool_any",
            "bool_all",
            "bool_any_dim",
            "bool_all_dim",
            "bool_equal",
            "bool_equal_elem",
            "bool_expand",
            "bool_into_float",
            "bool_into_int",
            "bool_flip",
            "bool_mask_fill",
            "bool_mask_where",
            "bool_permute",
            "bool_unfold",
        ],
    ),
    (
        "ActivationOps",
        &[
            "relu",
            "relu_backward",
            "softmax",
            "log_softmax",
            "softmin",
            "leaky_relu",
            "hard_sigmoid",
            "prelu",
            "sigmoid",
            "sigmoid_backward",
            "gelu",
            "gelu_backward",
            "log_sigmoid",
            "log_sigmoid_backward",
        ],
    ),
    (
        "ModuleOps",
        &[
            "unfold4d",
            "conv2d",
            "conv2d_x_backward",
            "conv2d_weight_backward",
            "conv2d_bias_backward",
            "conv_transpose2d",
            "conv_transpose2d_x_backward",
            "conv_transpose2d_weight_backward",
            "conv_transpose2d_bias_backward",
            "conv3d",
            "conv3d_x_backward",
            "conv3d_weight_backward",
            "conv3d_bias_backward",
            "conv_transpose3d",
            "conv_transpose3d_x_backward",
            "conv_transpose3d_weight_backward",
            "conv_transpose3d_bias_backward",
            "attention",
            "avg_pool2d",
            "avg_pool2d_backward",
            "adaptive_avg_pool2d",
            "adaptive_avg_pool2d_backward",
            "max_pool2d",
            "max_pool2d_with_indices",
            "max_pool2d_with_indices_backward",
            "linear_weight_backward",
            "linear_bias_backward",
            "embedding",
            "embedding_backward",
            "interpolate",
            "interpolate_backward",
            "deform_conv2d",
            "deform_conv2d_backward",
            "has_ctc_loss_backward",
            "ctc_loss",
            "ctc_loss_backward",
        ],
    ),
    ("QTensorOps", &["q_device", "q_to_device", "q_into_data"]),
    ("TransactionOps", &["tr_execute"]),
];

/// Every method of each op trait, as the pinned burn-backend declares it.
pub fn all_trait_methods() -> Result<Vec<(&'static str, Vec<Method>)>, String> {
    let root = workspace_root();
    let src = crate_source(&root, "burn-backend")?;
    let mut traits = Vec::new();
    for (name, file) in TRAITS {
        let path = src.join("src/backend").join(file);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        traits.push((*name, parse_trait(&text, name)?));
    }
    Ok(traits)
}

/// Whether the generator emits a placeholder for a method Burn already gives
/// a (failing) default body.
pub fn is_placeholder(name: &str) -> bool {
    PLACEHOLDERS.contains(&name)
}

const PLACEHOLDERS: &[&str] = &[
    "float_scatter_nd",
    "float_gather_nd",
    "int_scatter_nd",
    "int_gather_nd",
];

pub fn generate(check_only: bool) -> Result<(), String> {
    let root = workspace_root();
    let overridden = overridden();
    let traits: Vec<_> = all_trait_methods()?
        .into_iter()
        .map(|(name, methods)| (name, selected(name, methods)))
        .collect();
    check_overridden(&traits, overridden)?;
    let rendered = render(&traits, overridden)?;
    let generated = rustfmt(&rendered, &root)?;
    let dest = root.join("crates/burn-tt/src/generated/ops.rs");
    if check_only {
        let current = std::fs::read_to_string(&dest)
            .map_err(|e| format!("reading {}: {e}", dest.display()))?;
        if current == generated {
            println!(
                "ok: {} is up to date with burn-backend {BURN_VERSION}",
                dest.display()
            );
            Ok(())
        } else {
            Err(format!(
                "{} is out of date with burn-backend {BURN_VERSION}.\n\
                 Run `cargo xtask gen-burn-ops` and commit the result.",
                dest.display()
            ))
        }
    } else {
        std::fs::write(&dest, generated).map_err(|e| format!("writing {}: {e}", dest.display()))?;
        let count: usize = traits.iter().map(|(_, m)| m.len()).sum();
        println!("wrote {} ({count} methods)", dest.display());
        Ok(())
    }
}

/// Emit required methods, native overrides, and defaults that are only
/// unsupported placeholders in Burn. Other defaults compose our primitives.
pub fn selected(tr: &str, methods: Vec<Method>) -> Vec<Method> {
    let hand = hand_methods(overridden(), tr);
    methods
        .into_iter()
        .filter(|m| !m.defaulted || hand.contains(&m.name.as_str()) || is_placeholder(&m.name))
        .collect()
}

/// A pinned crate's source directory, from `cargo metadata`.
fn crate_source(root: &Path, krate: &str) -> Result<PathBuf, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--locked"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("could not run cargo metadata: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let json = String::from_utf8_lossy(&out.stdout);
    let needle = format!("{krate}-{BURN_VERSION}/Cargo.toml");
    let hit = json
        .split("\"manifest_path\":\"")
        .skip(1)
        .map(|rest| &rest[..rest.find('"').unwrap_or(0)])
        .find(|p| p.ends_with(&needle))
        .ok_or_else(|| format!("{krate} {BURN_VERSION} is not in the dependency graph"))?;
    Ok(Path::new(hit)
        .parent()
        .expect("a manifest has a directory")
        .to_path_buf())
}

pub fn check_overridden(
    traits: &[(&str, Vec<Method>)],
    overridden: &[(&str, &[&str])],
) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for (tr, names) in overridden {
        let Some((_, methods)) = traits.iter().find(|(t, _)| t == tr) else {
            return Err(format!("OVERRIDDEN names `{tr}`, which is not an op trait"));
        };
        for n in names.iter() {
            if !seen.insert((*tr, *n)) {
                return Err(format!("`{tr}::{n}` is overridden in two lists"));
            }
            if !methods.iter().any(|m| m.name == *n) {
                return Err(format!(
                    "OVERRIDDEN names `{tr}::{n}`, which burn-backend {BURN_VERSION} \
                     does not have"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
