//! The trait parser on a sample, what is generated for it, and the refusals.

use super::parse::strip_comments;
use super::*;

const SAMPLE: &str = r#"
pub trait FloatTensorOps<B: Backend> {
    /// A comment with a { brace.
    fn float_add(lhs: FloatTensor<B>, rhs: FloatTensor<B>) -> FloatTensor<B>;
    fn float_zeros(shape: Shape, device: &Device<B>, dtype: FloatDType) -> FloatTensor<B> {
        let x = "}";
        todo!()
    }
    fn float_sort_with_indices(
        tensor: FloatTensor<B>,
        dim: usize,
    ) -> (FloatTensor<B>, IntTensor<B>);
}
"#;

#[test]
fn parses_required_and_defaulted_methods_across_lines() {
    let m = parse_trait(SAMPLE, "FloatTensorOps").unwrap();
    let names: Vec<&str> = m.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        names,
        ["float_add", "float_zeros", "float_sort_with_indices"]
    );
    assert_eq!(m[1].args[1], ("device".into(), "&Device<B>".into()));
    assert_eq!(m[2].ret.as_deref(), Some("(FloatTensor<B>, IntTensor<B>)"));
}

#[test]
fn unsupported_methods_name_arguments_without_reading_tensor_values() {
    let m = selected(
        "FloatTensorOps",
        parse_trait(SAMPLE, "FloatTensorOps").unwrap(),
    );
    let out = render(&[("FloatTensorOps", m)], &[]).unwrap();
    assert!(out.contains("crate::unsupported::fail(\"float_add\""));
    assert!(out.contains("crate::unsupported::context(&lhs)"));
    assert!(out.contains("crate::report::enter(\"float_add\", false)"));
    assert!(!out.contains("fn float_zeros"));
}

#[test]
fn records_which_methods_have_defaults() {
    let m = parse_trait(SAMPLE, "FloatTensorOps").unwrap();
    let d: Vec<bool> = m.iter().map(|m| m.defaulted).collect();
    assert_eq!(d, [false, true, false]);
}

#[test]
fn composed_defaults_are_preserved_unless_overridden() {
    let m = parse_trait(SAMPLE, "FloatTensorOps").unwrap();
    let kept: Vec<_> = selected("FloatTensorOps", m)
        .into_iter()
        .map(|m| m.name)
        .collect();
    assert_eq!(kept, ["float_add", "float_sort_with_indices"]);
    let out = render(
        &[(
            "FloatTensorOps",
            parse_trait(SAMPLE, "FloatTensorOps").unwrap(),
        )],
        &[("FloatTensorOps", &["float_add"])],
    )
    .unwrap();
    assert!(out.contains("crate::ops::float::float_add(lhs, rhs)"));
}

#[test]
fn refuses_an_override_that_is_not_a_method() {
    let m = parse_trait(SAMPLE, "FloatTensorOps").unwrap();
    let traits = [("FloatTensorOps", m)];
    let err = check_overridden(&traits, &[("FloatTensorOps", &["float_nonexistent"])]).unwrap_err();
    assert!(err.contains("float_nonexistent"), "{err}");
    assert!(check_overridden(&traits, &[("FloatTensorOps", &["float_add"])]).is_ok());
}

#[test]
fn a_trait_may_repeat_across_lists_but_a_method_may_not() {
    let m = parse_trait(SAMPLE, "FloatTensorOps").unwrap();
    let traits = [("FloatTensorOps", m)];
    let split = [
        ("FloatTensorOps", &["float_add"][..]),
        ("FloatTensorOps", &["float_zeros"][..]),
    ];
    assert!(check_overridden(&traits, &split).is_ok());
    let twice = [
        ("FloatTensorOps", &["float_add"][..]),
        ("FloatTensorOps", &["float_add"][..]),
    ];
    let err = check_overridden(&traits, &twice).unwrap_err();
    assert!(err.contains("two lists"), "{err}");
}

#[test]
fn refuses_an_unknown_identifier() {
    let src = "pub trait FloatTensorOps<B: Backend> { fn f(x: FloatTensor<B>, y: Mystery) -> FloatTensor<B>; }";
    let m = parse_trait(src, "FloatTensorOps").unwrap();
    let err = render(&[("FloatTensorOps", m)], &[]).unwrap_err();
    assert!(err.contains("Mystery"), "{err}");
}

#[test]
fn refuses_generics_and_generates_unsupported_futures() {
    let g = "pub trait FloatTensorOps<B: Backend> { fn f<T>(x: FloatTensor<B>) -> T; }";
    assert!(parse_trait(g, "FloatTensorOps").is_err());
    let f = "pub trait FloatTensorOps<B: Backend> { fn f(x: FloatTensor<B>) -> impl Future<Output = TensorData> + Send; }";
    let m = parse_trait(f, "FloatTensorOps").unwrap();
    let generated = render(&[("FloatTensorOps", m)], &[]).unwrap();
    assert!(generated.contains("async move {"));
    assert!(generated.contains("crate::unsupported::fail"));
}

#[test]
fn strip_comments_keeps_only_the_quotes_of_a_string() {
    assert_eq!(strip_comments("a// drop this\nb"), "a\nb");
    assert_eq!(strip_comments("a/* drop\nthis */b"), "ab");
    // The contents are dropped, so braces in a default body cannot shift
    // `matching_body`'s depth: a char literal becomes a blank, a string
    // becomes empty, and an unterminated string is still closed.
    assert_eq!(
        strip_comments("let a = '{'; let b = \"{x}\";"),
        "let a = ' '; let b = \"\";"
    );
    assert_eq!(strip_comments("\"abc"), "\"\"");
}
