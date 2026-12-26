// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

use std::io::Write;

use goldenfile::Mint;
use lance_jsonb::Error;
use lance_jsonb::Number;
use lance_jsonb::constants::{MAX_JSON_PATH_DEPTH, MAX_JSON_PATH_LOGICAL_OPERATORS};
use lance_jsonb::jsonpath::parse_json_path;
use lance_jsonb::jsonpath::{Expr, Path, PathValue};
use rstest::rstest;

#[test]
fn test_json_path() {
    let mut mint = Mint::new("tests/it/testdata");
    let mut file = mint.new_goldenfile("json_path.txt").unwrap();
    let cases = &[
        r#"$"#,
        r#"$.*"#,
        r#"$.**"#,
        r#"$.**{2 to last}"#,
        r#"$[*]"#,
        r#"5 + 5"#,
        r#"10 - 5"#,
        r#"10 * 5"#,
        r#"10 / 5"#,
        r#"10 % 5"#,
        r#"$.store.book[*].*"#,
        // r#"$.store.book[*].* + 5"#,
        r#"$.store.book[0].price"#,
        r#"+$.store.book[0].price"#,
        r#"-$.store.book[0].price"#,
        r#"$.store.book[0].price + 5"#,
        r#"$.store.book[last].isbn"#,
        r"$.store.book[last].test_key\uD83D\uDC8E测试",
        r#"$.store.book[0,1, last - 2].price"#,
        r#"$.store.book[0,1 to last-1]"#,
        r#"$."store"."book""#,
        r#"$."st\"ore"."book\uD83D\uDC8E""#,
        r#"$[*].book.price ? (@ == 10)"#,
        r#"$.store.book?(@.price > 10).title"#,
        r#"$.store.book?(@.price < $.expensive).price"#,
        r#"$.store.book?(@.price < 10 && @.category == "fiction")"#,
        r#"$.store.book?(@.price > 10 || @.category == "reference")"#,
        r#"$.store.book?(@.price > 20 && (@.category == "reference" || @.category == "fiction"))"#,
        // compatible with Snowflake style path
        r#"[1][2]"#,
        r#"["k1"]["k2"]"#,
        r#"k1.k2:k3"#,
        r#"k1["k2"][1]"#,
        // predicates
        r#"$ > 1"#,
        r#"$.* == 0"#,
        r#"$[*] > 1"#,
        r#"$.a > $.b"#,
        r#"$.price > 10 || $.category == "reference""#,
        // exists expression
        r#"$.store.book?(exists(@.price?(@ > 20)))"#,
        r#"$.store?(exists(@.book?(exists(@.category?(@ == "fiction")))))"#,
        r#"$.store.book?(@ starts with "Nigel")"#,
        r#"$[*] ? (@.job == null) .name"#,
        // arithmetic functions
        r#"$.phones[0].number + 3"#,
        r#"7 - $[0]"#,
        r#"- $.phones[0].number"#,
    ];

    for case in cases {
        let json_path = parse_json_path(case.as_bytes()).unwrap();

        writeln!(file, "---------- Input ----------").unwrap();
        writeln!(file, "{case}").unwrap();
        writeln!(file, "---------- Output ---------").unwrap();
        writeln!(file, "{json_path}").unwrap();
        writeln!(file, "---------- AST ------------").unwrap();
        writeln!(file, "{json_path:#?}").unwrap();
        writeln!(file, "\n").unwrap();
    }
}

#[test]
fn test_json_path_display_round_trip() {
    // A name or string literal that contains a raw-name delimiter must render
    // in the quoted form; written verbatim it parses to a different path, or
    // fails to parse.
    let cases = [
        r#"$."a.b""#,
        r#"$."st\"ore"."b""#,
        r#"$["a\"b"]"#,
        r#"$.x?(@.y == "a\"b")"#,
        r#"$.x?(@.a == 1 && @.b == 2 && @.c == 3)"#,
        r#"$.x?(@.a == 1 || @.b == 2 && @.c == 3)"#,
        r#"$.x?(@.a == 1 && @.b == 2 || @.c == 3)"#,
        r#"$.x?(@.a == 1 && (@.b == 2 || @.c == 3))"#,
        r#"$.x?(@.a == 1 && (@.b == 2 && @.c == 3))"#,
    ];
    for case in cases {
        let json_path = parse_json_path(case.as_bytes()).unwrap();
        let text = json_path.to_string();
        assert_eq!(
            parse_json_path(text.as_bytes()),
            Ok(json_path),
            "{case} rendered as {text}"
        );
    }

    // A flat logical chain renders without a parenthesis per level: with one,
    // re-parsing would exceed the parser's nesting limit.
    let chain = |op: &str, operators: usize| {
        let rest = vec![format!(" {op} @.a == 1"); operators].concat();
        format!("$.a?(@.a == 1{rest})")
    };
    for path in [chain("&&", 100), chain("||", 100), chain("&&", 256)] {
        let json_path = parse_json_path(path.as_bytes()).unwrap();
        let text = json_path.to_string();
        assert_eq!(
            parse_json_path(text.as_bytes()),
            Ok(json_path),
            "{path} rendered as {text}"
        );
    }
}

#[rstest]
#[case::decimal("0.9", Number::Float64(0.9))]
#[case::large_decimal("1234.5", Number::Float64(1234.5))]
#[case::negative_decimal("-0.5", Number::Float64(-0.5))]
#[case::leading_dot(".9", Number::Float64(0.9))]
#[case::negative_leading_dot("-.5", Number::Float64(-0.5))]
#[case::trailing_dot("1.", Number::Float64(1.0))]
#[case::exponent("9E-1", Number::Float64(0.9))]
#[case::lowercase_exponent("9e-1", Number::Float64(0.9))]
#[case::positive_exponent("1e+3", Number::Float64(1000.0))]
#[case::decimal_exponent("1.25e2", Number::Float64(125.0))]
#[case::negative_exponent("-9E-1", Number::Float64(-0.9))]
#[case::zero("0", Number::UInt64(0))]
#[case::positive_integer("42", Number::UInt64(42))]
#[case::negative_integer("-42", Number::Int64(-42))]
#[case::exact_unsigned("9007199254740993", Number::UInt64(9007199254740993))]
#[case::exact_signed("-9007199254740993", Number::Int64(-9007199254740993))]
#[case::max_unsigned("18446744073709551615", Number::UInt64(u64::MAX))]
#[case::min_signed("-9223372036854775808", Number::Int64(i64::MIN))]
#[case::unsigned_overflow("18446744073709551616", Number::Float64(18446744073709551616.0))]
#[case::signed_overflow("-9223372036854775809", Number::Float64(-9223372036854775809.0))]
fn test_json_path_number(#[case] literal: &str, #[case] expected: Number) {
    let path = format!("$[*] ? (@.value == {literal})");
    let json_path = parse_json_path(path.as_bytes()).unwrap();
    let Path::FilterExpr(expr) = &json_path.paths[2] else {
        panic!("expected a filter expression: {json_path:?}");
    };
    let Expr::BinaryOp { right, .. } = expr.as_ref() else {
        panic!("expected a comparison: {expr:?}");
    };
    let Expr::Value(value) = right.as_ref() else {
        panic!("expected a literal: {right:?}");
    };
    let PathValue::Number(actual) = value.as_ref() else {
        panic!("expected a number: {value:?}");
    };
    // Number equality compares across variants; integer literals must keep their type.
    assert_eq!(
        std::mem::discriminant(actual),
        std::mem::discriminant(&expected)
    );
    assert_eq!(actual, &expected);
}

#[test]
fn test_json_path_error() {
    let cases = &[
        r#"$.["#,
        r#"$X"#,
        r#"$."#,
        r#"$.prop."#,
        r#"$.prop+."#,
        r#"$.."#,
        r#"$.prop.."#,
        r#"$.foo bar"#,
        r#"$[0, 1, 2 4]"#,
        r#"$['1','2',]"#,
        r#"$['1', ,'3']"#,
        r#"$['aaa'}'bbb']"#,
        r#"@ > 10"#,
        r#"$[*] ? (@.value > 0.9.1)"#,
        r#"$[*] ? (@.value > 9e)"#,
        r#"$[*] ? (@.value > 9E-)"#,
        r#"$[*] ? (@.value > 1.2e+)"#,
        r#"$[*] ? (@.value > 0.9abc)"#,
        // A string literal or name that is never closed.
        r#"$."abc"#,
        r#"$["abc"#,
        r#"$:"abc"#,
        r#"$.a?(@.b == "x"#,
        r#"$."abc\"#,
    ];

    for case in cases {
        let res = parse_json_path(case.as_bytes());
        assert_eq!(res, Err(Error::InvalidJsonPath), "{case}");
    }
}

/// The empty string is a valid key, so an empty quoted name selects it.
#[rstest::rstest]
#[case::dot("$.\"\"", Path::DotField(std::borrow::Cow::Borrowed("")))]
#[case::bracket("$[\"\"]", Path::ObjectField(std::borrow::Cow::Borrowed("")))]
#[case::colon("$:\"\"", Path::ColonField(std::borrow::Cow::Borrowed("")))]
fn test_json_path_empty_name(#[case] path: &str, #[case] expected: Path) {
    let json_path = parse_json_path(path.as_bytes()).unwrap();
    assert_eq!(json_path.paths.len(), 2);
    assert_eq!(json_path.paths[0], Path::Root);
    assert_eq!(json_path.paths[1], expected);
}

/// Every recursive rule of the grammar consumes a parenthesis, so the
/// nesting depth bounds the parser's recursion; and every `&&` or `||` adds
/// a level to the parsed tree, whose drop recurses. A path past either bound
/// is rejected instead of overflowing the stack.
#[test]
fn test_json_path_past_the_recursion_limit_is_rejected() {
    let nested = |depth: usize| format!("$.a?({}@.a == 1{})", "(".repeat(depth), ")".repeat(depth));
    // The filter's own `$?(` is one of the levels.
    assert!(parse_json_path(nested(MAX_JSON_PATH_DEPTH - 1).as_bytes()).is_ok());
    assert_eq!(
        parse_json_path(nested(MAX_JSON_PATH_DEPTH).as_bytes()),
        Err(Error::InvalidJsonPath)
    );
    assert_eq!(
        parse_json_path(format!("$.a?({}", "(".repeat(50_000)).as_bytes()),
        Err(Error::InvalidJsonPath)
    );
    // Parentheses inside a string literal are not nesting.
    let quoted = format!("$.a?(@.a == \"{}\")", "(".repeat(100));
    assert!(parse_json_path(quoted.as_bytes()).is_ok());

    let chain = |op: &str, operators: usize| {
        let rest = vec![format!(" {op} @.a == 1"); operators].concat();
        format!("$.a?(@.a == 1{rest})")
    };
    assert!(parse_json_path(chain("&&", MAX_JSON_PATH_LOGICAL_OPERATORS).as_bytes()).is_ok());
    assert_eq!(
        parse_json_path(chain("&&", MAX_JSON_PATH_LOGICAL_OPERATORS + 1).as_bytes()),
        Err(Error::InvalidJsonPath)
    );
    assert_eq!(
        parse_json_path(chain("||", 50_000).as_bytes()),
        Err(Error::InvalidJsonPath)
    );
}

/// A braced escape has no fixed width. Scanning it to its `}` keeps the walk
/// from stepping over the closing quote of the literal, which used to slice
/// past the end of the input.
#[test]
fn test_braced_escape_in_a_quoted_name() {
    let json_path = parse_json_path(br#"$."\u{41}".x"#).unwrap();
    assert_eq!(json_path.paths.len(), 3);
    assert_eq!(json_path.paths[0], Path::Root);
    assert_eq!(
        json_path.paths[1],
        Path::DotField(std::borrow::Cow::Borrowed("A"))
    );
    assert_eq!(
        json_path.paths[2],
        Path::DotField(std::borrow::Cow::Borrowed("x"))
    );

    // The same escape at the end of the input, and one with no closing quote
    // at all: neither may panic.
    assert!(parse_json_path(br#"$."\u{41}""#).is_ok());
    assert_eq!(
        parse_json_path(br#"$."\u{41}"#),
        Err(Error::InvalidJsonPath)
    );
    // An unquoted name with no closing quote takes the same guard.
    assert_eq!(parse_json_path(br#"$."abc"#), Err(Error::InvalidJsonPath));
}

#[test]
fn test_has_unpaired_surrogate_escape_ambiguity() {
    use lance_jsonb::jsonpath::has_unpaired_surrogate_escape_ambiguity;

    for ambiguous in [
        br#"$."\uD800\u0041""#.as_slice(),
        br#"$.\uD800\u0041"#,
        br#"\uD800\u0041"#,
        br#"$["\uD800\u0041"]"#,
        br#"$:"\uD800\u0041""#,
        br#"$."\u{D800}\u{41}""#,
        br#"$."\uD800\uD834\uDD1E""#,
    ] {
        assert!(
            has_unpaired_surrogate_escape_ambiguity(ambiguous),
            "expected ambiguity for {}",
            String::from_utf8_lossy(ambiguous)
        );
    }

    for unambiguous in [
        b"$.user.id".as_slice(),
        br#"$."\uD800A""#,
        br#"$."\uD834\uDD1E""#,
        br#"$."\\uD800\u0041""#,
        br#"$."\uD800\uD800""#,
        br#"$."\uD800\n""#,
    ] {
        assert!(
            !has_unpaired_surrogate_escape_ambiguity(unambiguous),
            "unexpected ambiguity for {}",
            String::from_utf8_lossy(unambiguous)
        );
    }
}
