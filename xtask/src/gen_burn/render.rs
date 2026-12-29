//! The generated file's text: native dispatch, refusals, and the imports their signatures need.

use std::collections::BTreeSet;

use super::{hand_methods, Method, BURN_VERSION, TRAITS};

/// Where each identifier the signatures use is imported from.
const IMPORTS: &[(&str, &str)] = &[
    ("FloatTensor", "burn_backend::tensor::FloatTensor"),
    ("IntTensor", "burn_backend::tensor::IntTensor"),
    ("BoolTensor", "burn_backend::tensor::BoolTensor"),
    ("QuantizedTensor", "burn_backend::tensor::QuantizedTensor"),
    ("Device", "burn_backend::tensor::Device"),
    ("TensorPrimitive", "burn_backend::TensorPrimitive"),
    ("Scalar", "burn_backend::Scalar"),
    ("BoolDType", "burn_backend::BoolDType"),
    ("IntDType", "burn_backend::IntDType"),
    ("FloatDType", "burn_backend::FloatDType"),
    ("Shape", "burn_backend::Shape"),
    ("Slice", "burn_backend::Slice"),
    ("TensorData", "burn_backend::TensorData"),
    ("Distribution", "burn_backend::Distribution"),
    ("ExecutionError", "burn_backend::ExecutionError"),
    ("Range", "core::ops::Range"),
    ("Vec", "alloc_vec::Vec"),
    ("Option", "core::option::Option"),
    ("ConvOptions", "burn_backend::ops::ConvOptions"),
    (
        "ConvTransposeOptions",
        "burn_backend::ops::ConvTransposeOptions",
    ),
    ("DeformConvOptions", "burn_backend::ops::DeformConvOptions"),
    (
        "DeformConv2dBackward",
        "burn_backend::ops::DeformConv2dBackward",
    ),
    (
        "InterpolateOptions",
        "burn_backend::ops::InterpolateOptions",
    ),
    ("GridSampleOptions", "burn_backend::ops::GridSampleOptions"),
    ("UnfoldOptions", "burn_backend::ops::UnfoldOptions"),
    (
        "AttentionModuleOptions",
        "burn_backend::ops::AttentionModuleOptions",
    ),
    (
        "MaxPool1dWithIndices",
        "burn_backend::ops::MaxPool1dWithIndices",
    ),
    ("MaxPool1dBackward", "burn_backend::ops::MaxPool1dBackward"),
    (
        "MaxPool2dWithIndices",
        "burn_backend::ops::MaxPool2dWithIndices",
    ),
    ("MaxPool2dBackward", "burn_backend::ops::MaxPool2dBackward"),
    (
        "TransactionPrimitive",
        "burn_backend::ops::TransactionPrimitive",
    ),
    (
        "TransactionPrimitiveData",
        "burn_backend::ops::TransactionPrimitiveData",
    ),
    ("QuantScheme", "burn_backend::quantization::QuantScheme"),
    (
        "QuantizationParametersPrimitive",
        "burn_backend::quantization::QuantizationParametersPrimitive",
    ),
    ("IndexingUpdateOp", "burn_backend::tensor::IndexingUpdateOp"),
    ("Future", "core::future::Future"),
];

/// Identifiers that need no import: the backend's own generic parameter,
/// primitive types, and paths.
const BUILTIN: &[&str] = &[
    "B", "usize", "bool", "f64", "f32", "i64", "u64", "u32", "i32", "Output", "Send", "Result",
    "static", "impl", "crate", "tensor", "mut",
];

/// Whether a type names the backend, and so converts.
fn names_backend(ty: &str) -> bool {
    words(ty).any(|w| w == "B")
}

fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty() && !w.chars().next().unwrap().is_ascii_digit())
}

/// `B` replaced by the backend, and `crate::` by `burn_backend::`.
fn for_backend(ty: &str) -> String {
    let ty = ty.replace("crate::", "burn_backend::");
    let mut out = String::new();
    let mut word = String::new();
    for c in ty.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            if word == "B" {
                out.push_str("TtBackend");
            } else {
                out.push_str(&word);
            }
            word.clear();
            out.push(c);
        }
    }
    out.pop();
    out
}

pub fn render(
    traits: &[(&str, Vec<Method>)],
    overridden: &[(&str, &[&str])],
) -> Result<String, String> {
    let mut used = BTreeSet::new();
    let mut impls = String::new();
    for (tr, methods) in traits {
        let hand = hand_methods(overridden, tr);
        impls.push_str(&format!("impl {tr}<TtBackend> for TtBackend {{\n"));
        for m in methods {
            for (_, ty) in &m.args {
                used.extend(words(ty).map(str::to_string));
            }
            if let Some(r) = &m.ret {
                used.extend(words(r).map(str::to_string));
            }
            let params: Vec<String> = m
                .args
                .iter()
                .map(|(p, t)| format!("{p}: {}", for_backend(t)))
                .collect();
            let ret = m
                .ret
                .as_ref()
                .map(|r| format!(" -> {}", for_backend(r)))
                .unwrap_or_default();
            let names: Vec<&str> = m
                .args
                .iter()
                .map(|(p, _)| p.trim_start_matches("mut ").trim())
                .collect();
            impls.push_str(&format!("fn {}({}){ret} {{\n", m.name, params.join(", ")));
            let is_hand = hand.contains(&m.name.as_str());
            let is_future = m.ret.as_deref().is_some_and(|r| r.contains("Future"));
            if is_future {
                impls.push_str("async move {\n");
            }
            impls.push_str(&format!(
                "let _op = crate::report::enter(\"{}\", {is_hand});\n",
                m.name
            ));
            if is_hand {
                // BF16 and F16 arithmetic have an explicit native F32 compute /
                // half-precision result policy. Metadata, raw transfers and views retain their
                // own dtype-aware implementation and never round view bytes.
                let floats: Vec<_> = m
                    .args
                    .iter()
                    .zip(&names)
                    .filter(|((_, ty), _)| ty == "FloatTensor<B>")
                    .map(|(_, name)| *name)
                    .collect();
                // BFP is physical storage, not dtype. This boundary is emitted
                // before matrix dispatch so compressed IDs never reach F32 ops.
                let optional: Vec<_> = m
                    .args
                    .iter()
                    .zip(&names)
                    .filter(|((_, ty), _)| ty == "Option<FloatTensor<B>>")
                    .map(|(_, name)| *name)
                    .collect();
                if m.name == "float_slice" {
                    impls.push_str("if tensor.storage_format() != crate::storage::StorageFormat::F32 { if let Some(view) = crate::ops::float::row_view(&tensor, slices) { return view; } }\n");
                }
                let keep = [
                    "float_device",
                    "float_into_data",
                    "float_to_device",
                    "float_reshape",
                    "float_transpose",
                    "float_swap_dims",
                    "float_permute",
                ];
                if !is_future && !floats.is_empty() && !keep.contains(&m.name.as_str()) {
                    let refs = floats.iter().map(|n| format!("&{n}")).collect::<Vec<_>>();
                    impls.push_str(&format!(
                        "let {}storage_inputs = {}[{}];\n",
                        if optional.is_empty() { "" } else { "mut " },
                        if optional.is_empty() { "" } else { "vec!" },
                        refs.join(", ")
                    ));
                    let end_borrow = if optional.is_empty() {
                        ""
                    } else {
                        "drop(storage_inputs);\n"
                    };
                    for name in &optional {
                        impls.push_str(&format!(
                            "if let Some(t) = &{name} {{ storage_inputs.push(t); }}\n"
                        ));
                    }
                    impls.push_str(&format!("if storage_inputs.iter().any(|t| t.storage_format() != crate::storage::StorageFormat::F32) {{\nlet result_storage = crate::ops::bfp_result_storage(\"{}\", &storage_inputs);\n{end_borrow}", m.name));
                    if m.name == "float_matmul" {
                        impls.push_str("if let Some(output) = crate::ops::bfp_matmul(&lhs, &rhs) { return output; }\n");
                    }
                    for name in &floats {
                        impls.push_str(&format!(
                            "let {name} = crate::ops::bfp_compute_input({name});\n"
                        ));
                    }
                    for name in &optional {
                        impls.push_str(&format!(
                            "let {name} = {name}.map(crate::ops::bfp_compute_input);\n"
                        ));
                    }
                    let call = format!("<Self as {tr}<Self>>::{}({})", m.name, names.join(", "));
                    if m.ret.as_deref() == Some("FloatTensor<B>") {
                        impls.push_str(&format!(
                            "return crate::ops::bfp_compute_result({call}, result_storage);\n"
                        ));
                    } else if m.ret.as_deref() == Some("MaxPool2dWithIndices<B>") {
                        impls.push_str(&format!("let mut output = {call};\noutput.output = output.output.with_storage(result_storage);\nreturn output;\n"));
                    } else {
                        impls.push_str(&format!("let _ = result_storage;\nreturn {call};\n"));
                    }
                    impls.push_str(&format!("}}\n{end_borrow}"));
                }
                let storage = [
                    "float_cast",
                    "float_into_data",
                    "float_to_device",
                    "float_reshape",
                    "float_swap_dims",
                    "float_transpose",
                    "float_permute",
                    "float_slice",
                    "float_flip",
                    "float_expand",
                    "attention",
                    "avg_pool2d",
                    "adaptive_avg_pool2d",
                    "float_slice_assign",
                    "float_cat",
                    "float_repeat_dim",
                    "conv2d",
                    "conv2d_x_backward",
                    "conv2d_weight_backward",
                    "conv2d_bias_backward",
                    "conv_transpose2d",
                    "conv_transpose2d_x_backward",
                    "conv_transpose2d_weight_backward",
                    "conv_transpose2d_bias_backward",
                    "unfold4d",
                    "deform_conv2d",
                    "deform_conv2d_backward",
                    "float_unfold",
                    "float_gather",
                    "float_select",
                    "float_scatter_add",
                    "float_select_add",
                    // A lookup moves rows (`float_select`): a BF16 table's as they lie, not the
                    // whole table widened a call (performance-log.md).
                    "embedding",
                ];
                let matrix_kind = match m.name.as_str() {
                    "float_add" | "float_add_scalar" => Some("ADD"),
                    "float_sub" | "float_sub_scalar" => Some("SUB"),
                    "float_mul" | "float_mul_scalar" => Some("MUL"),
                    _ => None,
                };
                if let Some(kind) = matrix_kind {
                    let args = if m.name.ends_with("_scalar") {
                        "num_traits::ToPrimitive::to_f64(&rhs).expect(\"a float scalar\") as f32, &lhs, None"
                    } else {
                        "0.0, &lhs, Some(&rhs)"
                    };
                    impls.push_str(&format!("if let Some(output) = crate::ops::matrix_float_op(tt_kernels::kind::{kind}, {args}) {{ return output; }}\n"));
                }
                // Ops that are one element-wise op on the card, which reads BF16 operands as they
                // lie and rounds its result once (roadmap W1, native BF16 arithmetic): bit for bit
                // the widened op narrowed, so a BF16 tensor goes to them as it is. F16, and every
                // other op (a composition would round each of its steps), widen as before.
                // `float_scatter_nd` moves BF16 rows whole where it can (a BF16 KV cache's write)
                // and widens itself where it cannot.
                const NATIVE_BF16: &[&str] = &[
                    "float_scatter_nd",
                    "float_add",
                    "float_sub",
                    "float_mul",
                    "float_div",
                    "float_add_scalar",
                    "float_sub_scalar",
                    "float_mul_scalar",
                    "float_div_scalar",
                    "float_exp",
                    "float_log",
                    "float_neg",
                    "float_abs",
                    "float_sqrt",
                    "float_recip",
                    "float_tanh",
                    "float_erf",
                    "float_sin",
                    "float_cos",
                    "float_log1p",
                    "relu",
                    "sigmoid",
                ];
                if !is_future && !floats.is_empty() && !storage.contains(&m.name.as_str()) {
                    let widens = if NATIVE_BF16.contains(&m.name.as_str()) {
                        "crate::tensor::is_half(compute_dtype) && compute_dtype != burn_backend::DType::BF16"
                    } else {
                        "crate::tensor::is_half(compute_dtype)"
                    };
                    impls.push_str(&format!(
                        "let compute_dtype = crate::ops::float_compute_dtype(&[{}]);\nif {widens} {{\n",
                        floats.iter().map(|name| format!("&{name}")).collect::<Vec<_>>().join(", ")
                    ));
                    if m.name == "float_matmul" {
                        impls.push_str("if let Some(output) = crate::ops::bf16_matmul(&lhs, &rhs) { return output; }\n");
                    }
                    for name in &floats {
                        impls.push_str(&format!(
                            "let {name} = crate::ops::float_compute_input({name});\n"
                        ));
                    }
                    // An optional operand (a bias) computes in F32 with the rest.
                    for name in &optional {
                        impls.push_str(&format!(
                            "let {name} = {name}.map(crate::ops::float_compute_input);\n"
                        ));
                    }
                    let call = format!(
                        "crate::ops::{}::{}({})",
                        module_of(tr),
                        m.name,
                        names.join(", ")
                    );
                    if m.ret.as_deref() == Some("FloatTensor<B>") {
                        impls.push_str(&format!(
                            "return crate::ops::cast_native({call}, compute_dtype);\n"
                        ));
                    } else if m.ret.as_deref() == Some("MaxPool2dWithIndices<B>") {
                        impls.push_str(&format!("let mut output = {call};\noutput.output = crate::ops::cast_native(output.output, compute_dtype);\nreturn output;\n"));
                    } else if m.ret.as_deref() == Some("MaxPool2dBackward<B>") {
                        impls.push_str(&format!("let mut output = {call};\noutput.x_grad = crate::ops::cast_native(output.x_grad, compute_dtype);\nreturn output;\n"));
                    } else if m.ret.as_deref() == Some("(FloatTensor<B>, IntTensor<B>)") {
                        // Values come back in the input's dtype; the indices are integers.
                        impls.push_str(&format!("let (values, indices) = {call};\nreturn (crate::ops::cast_native(values, compute_dtype), indices);\n"));
                    } else {
                        impls.push_str(&format!("return {call};\n"));
                    }
                    impls.push_str("}\n");
                }
                impls.push_str(&format!(
                    "crate::ops::{}::{}({})",
                    module_of(tr),
                    m.name,
                    names.join(", ")
                ));
                if is_future {
                    impls.push_str(".await\n}\n");
                }
                impls.push_str("\n}\n");
                continue;
            }
            let details: Vec<String> = m
                .args
                .iter()
                .zip(&names)
                .map(|((_, ty), n)| {
                    if names_backend(ty) || ty == "TensorData" {
                        format!("format!(\"{n}={{}}\", crate::unsupported::context(&{n}))")
                    } else {
                        format!("format!(\"{n}={{:?}}\", {n})")
                    }
                })
                .collect();
            let call = format!(
                "crate::unsupported::fail(\"{}\", [{}].join(\"; \"))",
                m.name,
                details.join(", ")
            );
            impls.push_str(&call);
            if is_future {
                impls.push_str("\n}\n");
            }
            impls.push_str("\n}\n");
        }
        impls.push_str("}\n\n");
    }

    let mut imports = String::new();
    for w in &used {
        if BUILTIN.contains(&w.as_str()) || TRAITS.iter().any(|(t, _)| t == w) {
            continue;
        }
        let Some((_, path)) = IMPORTS.iter().find(|(n, _)| n == w) else {
            return Err(format!(
                "a signature uses `{w}`, which gen_burn's IMPORTS does not know how to import"
            ));
        };
        if path.starts_with("alloc_vec") || path.starts_with("core::option") {
            continue;
        }
        imports.push_str(&format!("#[allow(unused_imports)]\nuse {path};\n"));
    }
    let trait_imports: Vec<&str> = TRAITS.iter().map(|(t, _)| *t).collect();
    Ok(format!(
        "//! Native dispatch and unsupported operations for `burn-backend` {BURN_VERSION};\n\
         //! Burn defaults compose the primitives implemented by this backend.\n\
         //!\n\
         //! @generated by `cargo xtask gen-burn-ops` from the pinned\n\
         //! burn-backend's op traits. Do not edit: `gen-burn-ops --check` fails\n\
         //! if this file and its source disagree.\n\n\
         // Signatures mirror Burn's traits, including explicit Future bounds.\n\
         #![allow(clippy::too_many_arguments, clippy::manual_async_fn, unused_variables)]\n\n\
         use burn_backend::ops::{{{}}};\n\
         {imports}\n\
         use crate::TtBackend;\n\n\
         {impls}",
        trait_imports.join(", ")
    ))
}

/// The `burn-tt/src/ops.rs` module holding a trait's hand-written methods.
fn module_of(tr: &str) -> &'static str {
    match tr {
        "FloatTensorOps" => "float",
        "IntTensorOps" => "int",
        "BoolTensorOps" => "bool",
        "ModuleOps" => "module",
        "ActivationOps" => "activation",
        "QTensorOps" => "quantized",
        "TransactionOps" => "transaction",
        _ => unreachable!("TRAITS lists every trait"),
    }
}
