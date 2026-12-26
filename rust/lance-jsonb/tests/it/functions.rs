// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use ethnum::I256;
use lance_jsonb::Date;
use lance_jsonb::Decimal64;
use lance_jsonb::Decimal128;
use lance_jsonb::Decimal256;
use lance_jsonb::Error;
use lance_jsonb::Interval;
use lance_jsonb::Number;
use lance_jsonb::OwnedJsonb;
use lance_jsonb::RawJsonb;
use lance_jsonb::Timestamp;
use lance_jsonb::TimestampTz;
use lance_jsonb::Value;
use lance_jsonb::from_raw_jsonb;
use lance_jsonb::jsonpath::Expr;
use lance_jsonb::jsonpath::JsonPath;
use lance_jsonb::jsonpath::Path;
use lance_jsonb::jsonpath::PathValue;
use lance_jsonb::jsonpath::Selector;
use lance_jsonb::jsonpath::parse_json_path;
use lance_jsonb::parse_value;

#[test]
fn test_path_exists() {
    let sources = vec![
        (r#"{"a":1,"b":2}"#, r#"$.a"#, true),
        (r#"{"a":1,"b":2}"#, r#"$.c"#, false),
        (r#"{"1example":1}"#, r#"1example"#, true),
        (r#"{"a":1,"b":2}"#, r#"$.a ? (@ == 1)"#, true),
        (r#"{"a":1,"b":2}"#, r#"$.a ? (@ > 1)"#, false),
        (
            r#"[{"confidence":0.8},{"confidence":0.95}]"#,
            r#"$[*] ? (@.confidence > 0.9)"#,
            true,
        ),
        (
            r#"[{"confidence":0.8},{"confidence":0.9}]"#,
            r#"$[*] ? (@.confidence > 9E-1)"#,
            false,
        ),
        (r#"[1234,1235]"#, r#"$[*] ? (@ > 1234.5)"#, true),
        (r#"[-1,0]"#, r#"$[*] ? (@ < -0.5)"#, true),
        (
            r#"[9007199254740992,9007199254740993]"#,
            r#"$[*] ? (@ == 9007199254740993)"#,
            true,
        ),
        (
            r#"[9007199254740992]"#,
            r#"$[*] ? (@ == 9007199254740993)"#,
            false,
        ),
        (r#"{"a":1,"b":[1,2,3]}"#, r#"$.b[0]"#, true),
        (r#"{"a":1,"b":[1,2,3]}"#, r#"$.b[3]"#, false),
        (
            r#"{"a":1,"b":[1,2,3]}"#,
            r#"$.b[1 to last] ? (@ >=2 && @ <=3)"#,
            true,
        ),
        // predicates always return true in path_exists.
        (r#"{"a":1,"b":[1,2,3]}"#, r#"$.b[1 to last] > 10"#, true),
        (r#"{"a":1,"b":[1,2,3]}"#, r#"$.b[1 to last] > 1"#, true),
    ];
    for (json, path, expect) in sources {
        let owned_jsonb = json.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();
        let json_path = parse_json_path(path.as_bytes()).unwrap();
        let res = Selector::new(raw_jsonb).exists(&json_path);
        assert_eq!(res, Ok(expect));
    }
}

/// A slice whose end resolves before its start, or that is applied to an empty
/// array, selects nothing, and an index past either end of the `i32` range is
/// clamped like any other. Resolving the bounds in `i32` and clamping only the
/// upper one used to wrap the end index to `usize::MAX` and never return.
#[test]
fn test_select_by_path_slice_out_of_range() {
    let sources = [
        (r#"{"a":[]}"#, r#"$.a[1 to last]"#, 0),
        (r#"{"a":[]}"#, r#"$.a[0 to 5]"#, 0),
        (r#"{"a":[1,2,3]}"#, r#"$.a[0 to -1]"#, 0),
        (r#"{"a":[1,2,3]}"#, r#"$.a[0 to last-5]"#, 0),
        (r#"{"a":[1,2,3]}"#, r#"$.a[0 to last+2147483647]"#, 3),
        (r#"{"a":[1,2,3]}"#, r#"$.a[last+2147483647]"#, 0),
        (r#"{"a":[1,2,3]}"#, r#"$.a[1 to last]"#, 2),
    ];
    let expected: Vec<usize> = sources.iter().map(|(_, _, count)| *count).collect();
    // The selection runs on a helper thread so that a regression fails after
    // the timeout instead of hanging the test binary.
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let counts: Vec<usize> = sources
            .iter()
            .map(|(json, path, _)| {
                let owned_jsonb = json.parse::<OwnedJsonb>().unwrap();
                let json_path = parse_json_path(path.as_bytes()).unwrap();
                Selector::new(owned_jsonb.as_raw())
                    .select_values(&json_path)
                    .unwrap()
                    .len()
            })
            .collect();
        tx.send(counts).unwrap();
    });
    let counts = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slice selection did not return");
    assert_eq!(counts, expected);
}

#[test]
fn test_path_exists_expr() {
    let source = r#"{"items": [
        {"id": 0, "name": "Andrew", "car": "Volvo"},
        {"id": 1, "name": "Fred", "car": "BMW"},
        {"id": 2, "name": "James"},
        {"id": 3, "name": "Ken"}
    ]}"#;
    let paths = vec![
        (
            "$.items[*]?(exists($.items))",
            r#"[
                {"id": 0, "name": "Andrew", "car": "Volvo"},
                {"id": 1, "name": "Fred", "car": "BMW"},
                {"id": 2, "name": "James"},
                {"id": 3, "name": "Ken"}
            ]"#,
        ),
        (
            "$.items[*]?(exists(@.car))",
            r#"[
                {"id": 0, "name": "Andrew", "car": "Volvo"},
                {"id": 1, "name": "Fred", "car": "BMW"}
            ]"#,
        ),
        (
            r#"$.items[*]?(exists(@.car?(@ == "Volvo")))"#,
            r#"[
                {"id": 0, "name": "Andrew", "car": "Volvo"}
            ]"#,
        ),
        (
            r#"$.items[*]?(exists(@.car) && @.id >= 1)"#,
            r#"[
                {"id": 1, "name": "Fred", "car": "BMW"}
            ]"#,
        ),
        (
            r#"$ ? (exists(@.items[*]?(exists(@.car))))"#,
            r#"[{"items": [
                {"id": 0, "name": "Andrew", "car": "Volvo"},
                {"id": 1, "name": "Fred", "car": "BMW"},
                {"id": 2, "name": "James"},
                {"id": 3, "name": "Ken"}
            ]}]"#,
        ),
        (
            r#"$ ? (exists(@.items[*]?(exists(@.car) && @.id == 5)))"#,
            r#"[]"#,
        ),
    ];

    let owned_jsonb = source.parse::<OwnedJsonb>().unwrap();
    let raw_jsonb = owned_jsonb.as_raw();
    for (path, expected) in paths {
        let json_path = parse_json_path(path.as_bytes()).unwrap();
        let values = Selector::new(raw_jsonb).select_values(&json_path).unwrap();
        let actual = values
            .iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let expected_buf = parse_value(expected.as_bytes()).unwrap().to_vec();
        assert_eq!(
            format!("[{actual}]"),
            RawJsonb::new(&expected_buf).to_string()
        );
    }
}

#[test]
fn test_select_by_path() {
    let source = r#"{"name":"Fred","phones":[{"type":"home","number":3720453},{"type":"work","number":5062051}],"car_no":123,"测试\"\uD83D\uDC8E":"ab","numbers":[2,3,4],"key":null,"big":18446744073709551615,"two63":9223372036854775808,"neg":-1,"neg5":-5,"neg_min":-9223372036854775808}"#;

    let paths = vec![
        (r#"$.name"#, vec![r#""Fred""#]),
        (
            r#"$.phones"#,
            vec![r#"[{"type":"home","number":3720453},{"type":"work","number":5062051}]"#],
        ),
        (r#"$.phones.*"#, vec![]),
        (
            r#"$.phones[*]"#,
            vec![
                r#"{"type":"home","number":3720453}"#,
                r#"{"type":"work","number":5062051}"#,
            ],
        ),
        (
            r#"$.phones.**"#,
            vec![
                r#"[{"type":"home","number":3720453},{"type":"work","number":5062051}]"#,
                r#"{"type":"home","number":3720453}"#,
                r#"3720453"#,
                r#""home""#,
                r#"{"type":"work","number":5062051}"#,
                r#"5062051"#,
                r#""work""#,
            ],
        ),
        (
            r#"$.phones.**{1 to last}"#,
            vec![
                r#"{"type":"home","number":3720453}"#,
                r#"3720453"#,
                r#""home""#,
                r#"{"type":"work","number":5062051}"#,
                r#"5062051"#,
                r#""work""#,
            ],
        ),
        (r#"$.phones[0].*"#, vec![r#"3720453"#, r#""home""#]),
        (r#"$.phones[0].type"#, vec![r#""home""#]),
        (r#"$.phones[*].type[*]"#, vec![r#""home""#, r#""work""#]),
        (
            r#"$.phones[0 to last].number"#,
            vec![r#"3720453"#, r#"5062051"#],
        ),
        (
            r#"$.phones[0 to last]?(4 == 4)"#,
            vec![
                r#"{"type":"home","number":3720453}"#,
                r#"{"type":"work","number":5062051}"#,
            ],
        ),
        (
            r#"$.phones[0 to last]?(@.type == "home")"#,
            vec![r#"{"type":"home","number":3720453}"#],
        ),
        (
            r#"$.phones[0 to last]?(@.number == 3720453)"#,
            vec![r#"{"type":"home","number":3720453}"#],
        ),
        (
            r#"$.phones[0 to last]?(@.number == 3720453 || @.type == "work")"#,
            vec![
                r#"{"type":"home","number":3720453}"#,
                r#"{"type":"work","number":5062051}"#,
            ],
        ),
        (
            r#"$.phones[0 to last]?(@.number == 3720453 && @.type == "work")"#,
            vec![],
        ),
        (
            r#"$.car_no?($.name == "Fred" && $.car_no != null)"#,
            vec![r#"123"#],
        ),
        (r#"$.car_no"#, vec![r#"123"#]),
        (r#"$.测试\"\uD83D\uDC8E"#, vec![r#""ab""#]),
        // predicates return the result of the filter expression.
        (r#"$.phones[0 to last].number == 3720453"#, vec!["true"]),
        (r#"$.phones[0 to last].type == "workk""#, vec!["false"]),
        (r#"$.name == "Fred" && $.car_no == 123"#, vec!["true"]),
        (
            r#"$.phones[*] ? (@.type starts with "ho")"#,
            vec![r#"{"type":"home","number":3720453}"#],
        ),
        // arithmetic functions
        (r#"$.phones[0].number + 3"#, vec![r#"3720456"#]),
        (r#"$.phones[0].number % 10"#, vec![r#"3"#]),
        (r#"7 - $.phones[1].number"#, vec![r#"-5062044"#]),
        (r#"+$.numbers"#, vec![r#"2"#, r#"3"#, r#"4"#]),
        (r#"-$.numbers"#, vec![r#"-2"#, r#"-3"#, r#"-4"#]),
        (r#"$.numbers[1] / 2"#, vec![r#"1.5"#]),
        (r#"$.numbers[0]+0.9"#, vec!["2.9"]),
        (r#"9E-1+$.numbers[0]"#, vec!["2.9"]),
        // u64 values above i64::MAX must stay exact through arithmetic:
        // narrowing them through i64 casts wraps and returns wrong values.
        (r#"$.big + $.neg"#, vec![r#"18446744073709551614"#]),
        (r#"$.big - 1"#, vec![r#"18446744073709551614"#]),
        (r#"$.two63 - 0"#, vec![r#"9223372036854775808"#]),
        (r#"$.big % -2"#, vec![r#"1"#]),
        (r#"$.neg5 % $.big"#, vec![r#"-5"#]),
        (r#"$.neg_min % $.big"#, vec![r#"-9223372036854775808"#]),
        (r#"$.neg_min % $.two63"#, vec![r#"0"#]),
        (r#"$.two63 - $.neg"#, vec![r#"9223372036854775809"#]),
        (r#"$.neg * $.two63"#, vec![r#"-9223372036854775808"#]),
        (r#"-$.two63"#, vec![r#"-9223372036854775808"#]),
    ];

    let owned_jsonb = source.parse::<OwnedJsonb>().unwrap();
    let raw_jsonb = owned_jsonb.as_raw();
    for (path, expects) in paths {
        let json_path = parse_json_path(path.as_bytes()).unwrap();
        let res = Selector::new(raw_jsonb).select_values(&json_path);
        assert!(res.is_ok());
        let owned_jsonbs = res.unwrap();
        assert_eq!(owned_jsonbs.len(), expects.len());
        for (owned_jsonb, expect) in owned_jsonbs.into_iter().zip(expects.iter()) {
            let expected_buf = parse_value(expect.as_bytes()).unwrap().to_vec();
            assert_eq!(owned_jsonb.as_raw(), RawJsonb::new(&expected_buf));
        }
    }
}

#[test]
fn test_select_by_index_union() {
    let array: OwnedJsonb = "[0, 1, 2, 3, 4, 5, 6, 7]".parse().unwrap();
    let texts = |path: &str| {
        let json_path = parse_json_path(path.as_bytes()).unwrap();
        let values = Selector::new(array.as_raw())
            .select_values(&json_path)
            .unwrap();
        values
            .iter()
            .map(|value| value.as_raw().to_string())
            .collect::<Vec<_>>()
    };

    assert_eq!(texts("$[0, 5, 3]"), ["0", "5", "3"]);
    assert_eq!(texts("$[2, 2]"), ["2", "2"]);
    assert_eq!(texts("$[0 to 2, 1]"), ["0", "1", "2", "1"]);
    assert_eq!(texts("$[last - 1 to last]"), ["6", "7"]);
    assert_eq!(
        texts("$[0 to last]"),
        ["0", "1", "2", "3", "4", "5", "6", "7"]
    );
    assert!(texts("$[8]").is_empty());
    assert!(texts("$[5 to 3]").is_empty());
    assert!(texts("$[0 to -1]").is_empty());
}

#[test]
fn test_select_by_filter_wildcard_compare() {
    // A wildcard comparison (`@.x[*] == 1`) is existential: any pair
    // comparing true selects the item. An incomparable pair (e.g. null vs
    // number) must not abort the search, otherwise the filter result would
    // depend on the order of elements inside the array.
    let sources = vec![
        // Both elements match: in the second one the incomparable null
        // precedes the matching 1.
        (
            r#"{"items":[{"x":[1,null]},{"x":[null,1]}]}"#,
            r#"$.items[*]?(@.x[*] == 1)"#,
            vec![r#"{"x":[1,null]}"#, r#"{"x":[null,1]}"#],
        ),
        // Items whose arrays differ only in element order must agree.
        (
            r#"{"items":[{"x":[1,null]}]}"#,
            r#"$.items[*]?(@.x[*] == 1)"#,
            vec![r#"{"x":[1,null]}"#],
        ),
        (
            r#"{"items":[{"x":[null,1]}]}"#,
            r#"$.items[*]?(@.x[*] == 1)"#,
            vec![r#"{"x":[null,1]}"#],
        ),
        // A root predicate reports the same existential result.
        (r#"{"x":[null,1]}"#, r#"$.x[*] == 1"#, vec![r#"true"#]),
        // No pair compares true: SQL-style unknown still filters the item
        // out, with or without an incomparable pair present.
        (
            r#"{"items":[{"x":[2,null]},{"x":[null]}]}"#,
            r#"$.items[*]?(@.x[*] == 1)"#,
            vec![],
        ),
        // The connectives follow the same SQL three-valued logic: a true
        // disjunct selects the item even when the other one is unknown.
        (
            r#"{"items":[{"a":1,"b":{"x":1}},{"a":0,"b":2}]}"#,
            r#"$.items[*]?(@.a == 1 || @.b == 2)"#,
            vec![r#"{"a":1,"b":{"x":1}}"#, r#"{"a":0,"b":2}"#],
        ),
        // The standalone form reports unknown as null, so the same shape is
        // true under `||` and false under `&&`.
        (
            r#"{"a":1,"b":"x"}"#,
            r#"$.a == 1 || $.b == 2"#,
            vec![r#"true"#],
        ),
        (
            r#"{"a":0,"b":"x"}"#,
            r#"$.a == 1 && $.b == 2"#,
            vec![r#"false"#],
        ),
        (
            r#"{"a":"x","b":"y"}"#,
            r#"$.a == 1 || $.b == 2"#,
            vec![r#"null"#],
        ),
        // Converting the integer to f64 would round it to the filter value.
        (
            r#"{"items":[{"n":9007199254740992},{"n":9007199254740993}]}"#,
            r#"$.items[*]?(@.n == 9007199254740992.0)"#,
            vec![r#"{"n":9007199254740992}"#],
        ),
        // The float's exact integer value differs from its shortest rendering.
        (
            r#"{"items":[{"n":1000000000000000100},{"n":1000000000000000128}]}"#,
            r#"$.items[*]?(@.n == 1000000000000000128.0)"#,
            vec![r#"{"n":1000000000000000128}"#],
        ),
        // unknown || false is still unknown, and true && unknown is too.
        (
            r#"{"a":0,"b":"y"}"#,
            r#"$.a == 1 || $.b == 2"#,
            vec![r#"null"#],
        ),
        (
            r#"{"a":1,"b":"x"}"#,
            r#"$.a == 1 && $.b == 2"#,
            vec![r#"null"#],
        ),
    ];

    for (source, path, expects) in sources {
        let owned_jsonb = source.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();
        let json_path = parse_json_path(path.as_bytes()).unwrap();
        let res = Selector::new(raw_jsonb).select_values(&json_path);
        assert!(res.is_ok());
        let owned_jsonbs = res.unwrap();
        assert_eq!(owned_jsonbs.len(), expects.len(), "path: {path}");
        for (owned_jsonb, expect) in owned_jsonbs.into_iter().zip(expects.iter()) {
            let expected_buf = parse_value(expect.as_bytes()).unwrap().to_vec();
            assert_eq!(owned_jsonb.as_raw(), RawJsonb::new(&expected_buf));
        }
    }
}

/// Arithmetic is not a predicate. Inside a filter it can only be a mistake,
/// so it is rejected like every other non-boolean operand is, instead of
/// parsing and then selecting nothing.
#[test]
fn test_filter_rejects_arithmetic() {
    for path in [
        r#"$.items[*]?(@.a + 1)"#,
        r#"$.items[*]?(@.a == 1 || @.b + 1)"#,
        r#"$.items[*]?(-@.a)"#,
        r#"$.items[*]?(@.a)"#,
        r#"$.items[*]?(@.a && @.b)"#,
    ] {
        assert_eq!(
            parse_json_path(path.as_bytes()),
            Err(Error::InvalidJsonPath),
            "path: {path}"
        );
    }
    // At the root of the expression arithmetic stays a computation.
    let owned_jsonb = r#"{"items":[{"a":1}]}"#.parse::<OwnedJsonb>().unwrap();
    let json_path = parse_json_path(br#"$.items[0].a + 1"#).unwrap();
    let values = Selector::new(owned_jsonb.as_raw())
        .select_values(&json_path)
        .unwrap();
    assert_eq!(values.len(), 1);
    assert_eq!(values[0].as_raw().to_string(), "2");
}

#[test]
fn test_get_by_index() {
    let sources = vec![
        (r#"1234"#, 0, None),
        (r#"[]"#, 0, None),
        (r#"[1,2,3]"#, 1, Some(Value::Number(Number::UInt64(2)))),
        (r#"["a","b","c"]"#, 0, Some(Value::String(Cow::from("a")))),
    ];

    for (s, idx, expect) in sources {
        let owned_jsonb = s.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();
        let res = raw_jsonb.get_by_index(idx);
        assert!(res.is_ok());
        let owned_jsonb_opt = res.unwrap();
        match expect {
            Some(expect) => {
                assert!(owned_jsonb_opt.is_some());
                let owned_jsonb = owned_jsonb_opt.unwrap();
                let expected_buf = expect.to_vec();
                assert_eq!(owned_jsonb.to_vec(), expected_buf);
            }
            None => assert_eq!(owned_jsonb_opt, None),
        }
    }
}

#[test]
fn test_array_elements_stops_after_a_decode_error() {
    // An array header claiming two elements with no entries behind it: the
    // first element fails to decode and the iterator ends there, rather than
    // returning the same error on every call.
    let owned_jsonb = OwnedJsonb::from(vec![0x80, 0, 0, 2]);
    let raw_jsonb = owned_jsonb.as_raw();
    assert_eq!(raw_jsonb.array_len().unwrap(), Some(2));

    let mut elements = raw_jsonb.array_elements().unwrap().unwrap();
    assert!(elements.next().unwrap().is_err());
    assert!(elements.next().is_none());
    assert_eq!(elements.size_hint(), (0, Some(0)));
}

#[test]
fn test_get_by_index_reports_a_decode_error_before_the_index() {
    // Two declared elements; the first string's payload is missing. Asking
    // for the second reports the corrupt data rather than a missing element,
    // which is what `nth` returned once a failed read ended the iterator.
    let bytes = [0x80, 0, 0, 2, 0x10, 0, 0, 1, 0, 0, 0, 0];
    assert!(matches!(
        RawJsonb::new(&bytes).get_by_index(1),
        Err(Error::InvalidJsonb)
    ));

    // An index past the declared length is still a missing element.
    assert_eq!(RawJsonb::new(&bytes).get_by_index(2).unwrap(), None);
}

#[test]
fn test_json_text_is_not_decoded_as_jsonb() {
    // A JSON document starting with `"` or a digit lands inside the JSONB
    // scalar header range. Its jentry is not a valid scalar entry, so these
    // bytes are rejected instead of decoded as false/true/null.
    for text in [
        br#""2024-01-01""#.as_slice(),
        b"12345678".as_slice(),
        b"1234\n\n\n\n".as_slice(),
    ] {
        let raw_jsonb = RawJsonb::new(text);
        assert!(raw_jsonb.try_to_string().is_err(), "{raw_jsonb:?}");
        assert_eq!(
            raw_jsonb.to_string(),
            String::from_utf8_lossy(text),
            "{raw_jsonb:?}"
        );
    }
}

#[test]
fn test_check_root_header_distinguishes_jsonb_from_text() {
    for text in [
        r#"{"a": [1, "two", null, true, {}, []], "b": 2.5}"#,
        r#"[0, -1, 3.25, 1e300]"#,
        r#""s""#,
        "true",
        "[]",
        "{}",
    ] {
        let owned: OwnedJsonb = text.parse().unwrap();
        assert!(owned.as_raw().check_root_header().is_ok(), "{text}");
    }

    // '[' overlaps the object header range. Whitespace, quotes and digits
    // overlap the scalar header range.
    for text in [
        br#"{"a": 1}"#.as_slice(),
        b"[1, 2, 3]".as_slice(),
        b"    null".as_slice(),
        br#""2024-01-01""#.as_slice(),
        b"12345678".as_slice(),
        b"1234\n\n\n\n".as_slice(),
    ] {
        assert!(RawJsonb::new(text).check_root_header().is_err(), "{text:?}");
    }
}

#[test]
fn test_invalid_utf8_is_rejected() {
    fn with_invalid_utf8(json: &str, payload_offset: usize) -> OwnedJsonb {
        let mut data = json.parse::<OwnedJsonb>().unwrap().to_vec();
        data[payload_offset] = 0xff;
        OwnedJsonb::from(data)
    }

    fn assert_invalid_utf8<T: std::fmt::Debug>(result: Result<T, Error>) {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidUtf8));
        assert_eq!(error.to_string(), "InvalidUtf8");
    }

    fn assert_serde_invalid_utf8(raw: &RawJsonb<'_>) {
        let error = serde_json::to_string(raw).unwrap_err();
        assert!(
            error.to_string().contains("invalid utf-8"),
            "unexpected error: {error}"
        );
    }

    // A scalar header and its JEntry occupy the first eight bytes.
    let scalar = with_invalid_utf8(r#""a""#, 8);
    let raw = scalar.as_raw();
    assert_invalid_utf8(from_raw_jsonb::<String>(&raw));
    assert_invalid_utf8(raw.to_str());
    assert_serde_invalid_utf8(&raw);

    // A one-element array header and its JEntry also occupy eight bytes.
    let array = with_invalid_utf8(r#"["a"]"#, 8);
    let raw = array.as_raw();
    assert_invalid_utf8(raw.get_by_index(0));
    let mut elements = raw.array_elements().unwrap().unwrap();
    assert_invalid_utf8(elements.next().unwrap());
    assert!(elements.next().is_none());
    assert_serde_invalid_utf8(&raw);

    // An object header and two JEntries occupy twelve bytes. The one-byte key
    // precedes the value payload.
    let object_value = with_invalid_utf8(r#"{"a":"b"}"#, 13);
    let raw = object_value.as_raw();
    assert_invalid_utf8(raw.get_by_name("a", false));
    let path = parse_json_path(b"$.*").unwrap();
    assert_invalid_utf8(Selector::new(raw).select_values(&path));
    assert_serde_invalid_utf8(&raw);

    let object_key = with_invalid_utf8(r#"{"a":"b"}"#, 12);
    assert_serde_invalid_utf8(&object_key.as_raw());

    let unicode = r#"{"emoji":"💎","ключ":"значение"}"#;
    let valid = unicode.parse::<OwnedJsonb>().unwrap();
    assert_eq!(valid.as_raw().to_string(), unicode);
}

#[test]
fn test_get_by_name() {
    let sources = vec![
        (r#"true"#, "a".to_string(), None),
        (r#"[1,2,3]"#, "a".to_string(), None),
        (r#"{"a":"v1","b":[1,2,3]}"#, "k".to_string(), None),
        (
            r#"{"Aa":"v1", "aA":"v2", "aa":"v3"}"#,
            "aa".to_string(),
            Some(Value::String(Cow::from("v3"))),
        ),
        (
            r#"{"Aa":"v1", "aA":"v2", "aa":"v3"}"#,
            "AA".to_string(),
            None,
        ),
    ];

    for (s, name, expect) in sources {
        let owned_jsonb = s.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();
        let res = raw_jsonb.get_by_name(&name, false);
        assert!(res.is_ok());
        let owned_jsonb_opt = res.unwrap();
        match expect {
            Some(expect) => {
                assert!(owned_jsonb_opt.is_some());
                let owned_jsonb = owned_jsonb_opt.unwrap();
                let expected_buf = expect.to_vec();
                assert_eq!(owned_jsonb.to_vec(), expected_buf);
            }
            None => assert_eq!(owned_jsonb_opt, None),
        }
    }
}

#[test]
fn test_get_by_name_ignore_case() {
    let sources = vec![
        (r#"true"#, "a".to_string(), None),
        (r#"[1,2,3]"#, "a".to_string(), None),
        (r#"{"a":"v1","b":[1,2,3]}"#, "k".to_string(), None),
        (
            r#"{"Aa":"v1", "aA":"v2", "aa":"v3"}"#,
            "aa".to_string(),
            Some(Value::String(Cow::from("v3"))),
        ),
        (
            r#"{"Aa":"v1", "aA":"v2", "aa":"v3"}"#,
            "AA".to_string(),
            Some(Value::String(Cow::from("v1"))),
        ),
    ];

    for (s, name, expect) in sources {
        let owned_jsonb = s.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();
        let res = raw_jsonb.get_by_name(&name, true);
        assert!(res.is_ok());
        let owned_jsonb_opt = res.unwrap();
        match expect {
            Some(expect) => {
                assert!(owned_jsonb_opt.is_some());
                let owned_jsonb = owned_jsonb_opt.unwrap();
                let expected_buf = expect.to_vec();
                assert_eq!(owned_jsonb.to_vec(), expected_buf);
            }
            None => assert_eq!(owned_jsonb_opt, None),
        }
    }
}

#[test]
fn test_compare() {
    let sources = vec![
        (r#"null"#, r#"null"#, Ordering::Equal),
        (r#"null"#, r#"[1,2,3]"#, Ordering::Greater),
        (r#"null"#, r#"{"k":"v"}"#, Ordering::Greater),
        (r#"null"#, r#"123.45"#, Ordering::Greater),
        (r#"null"#, r#""abcd""#, Ordering::Greater),
        (r#"null"#, r#"true"#, Ordering::Greater),
        (r#"null"#, r#"false"#, Ordering::Greater),
        (r#""abcd""#, r#"null"#, Ordering::Less),
        (r#""abcd""#, r#""def""#, Ordering::Less),
        (r#""abcd""#, r#"123.45"#, Ordering::Greater),
        (r#""abcd""#, r#"true"#, Ordering::Greater),
        (r#""abcd""#, r#"false"#, Ordering::Greater),
        (r#"123"#, r#"12.3"#, Ordering::Greater),
        (r#"123"#, r#"123"#, Ordering::Equal),
        (r#"123"#, r#"456.7"#, Ordering::Less),
        (r#"12.3"#, r#"12"#, Ordering::Greater),
        (r#"-12.3"#, r#"12"#, Ordering::Less),
        (r#"123"#, r#"true"#, Ordering::Greater),
        (r#"123"#, r#"false"#, Ordering::Greater),
        (r#"true"#, r#"true"#, Ordering::Equal),
        (r#"true"#, r#"false"#, Ordering::Greater),
        (r#"false"#, r#"true"#, Ordering::Less),
        (r#"false"#, r#"false"#, Ordering::Equal),
        (r#"[1,2,3]"#, r#"null"#, Ordering::Less),
        (r#"[1,2,3]"#, r#"[1,2,3]"#, Ordering::Equal),
        (r#"[1,2,3]"#, r#"[1,2]"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"[]"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"[3]"#, Ordering::Less),
        (r#"[1,2,3]"#, r#"["a"]"#, Ordering::Less),
        (r#"[1,2,3]"#, r#"[true]"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"[1,2,3,4]"#, Ordering::Less),
        (r#"[1,2,3]"#, r#"{"k":"v"}"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#""abcd""#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"1234"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"12.34"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"true"#, Ordering::Greater),
        (r#"[1,2,3]"#, r#"false"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"null"#, Ordering::Less),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"[1,2,3]"#, Ordering::Less),
        (
            r#"{"k1":"v1","k2":"v2"}"#,
            r#"{"k1":"v1","k2":"v2"}"#,
            Ordering::Equal,
        ),
        (
            r#"{"k1":"v1","k2":"v2"}"#,
            r#"{"k":"v1","k2":"v2"}"#,
            Ordering::Greater,
        ),
        (
            r#"{"k1":"v1","k2":"v2"}"#,
            r#"{"k1":"a1","k2":"v2"}"#,
            Ordering::Greater,
        ),
        (r#"{"k1":123}"#, r#"{"k1":123,"k2":111}"#, Ordering::Less),
        (r#"{"k1":123,"k2":111}"#, r#"{"k1":123}"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"{"a":1}"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"{}"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#""ab""#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"123"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"12.34"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"true"#, Ordering::Greater),
        (r#"{"k1":"v1","k2":"v2"}"#, r#"false"#, Ordering::Greater),
    ];

    for (left, right, expected) in sources {
        let left_owned_jsonb = left.parse::<OwnedJsonb>().unwrap();
        let left_raw_jsonb = left_owned_jsonb.as_raw();
        let right_owned_jsonb = right.parse::<OwnedJsonb>().unwrap();
        let right_raw_jsonb = right_owned_jsonb.as_raw();

        let res = left_raw_jsonb.cmp(&right_raw_jsonb);
        assert_eq!(res, expected);
    }
}

#[test]
fn test_to_type() {
    let sources = vec![
        (r#"null"#, None, None, None, None),
        (
            r#"true"#,
            Some(true),
            Some(1_i64),
            Some(1_f64),
            Some("true".to_string()),
        ),
        (
            r#"false"#,
            Some(false),
            Some(0_i64),
            Some(0_f64),
            Some("false".to_string()),
        ),
        (
            r#"1"#,
            None,
            Some(1_i64),
            Some(1_f64),
            Some("1".to_string()),
        ),
        (
            r#"-2"#,
            None,
            Some(-2_i64),
            Some(-2_f64),
            Some("-2".to_string()),
        ),
        (
            r#"1.2"#,
            None,
            Some(1_i64),
            Some(1.2_f64),
            Some("1.2".to_string()),
        ),
        (
            r#"1.5"#,
            None,
            Some(2_i64),
            Some(1.5_f64),
            Some("1.5".to_string()),
        ),
        (
            r#"-1.5"#,
            None,
            Some(-2_i64),
            Some(-1.5_f64),
            Some("-1.5".to_string()),
        ),
        (
            r#"1e-1"#,
            None,
            Some(0_i64),
            Some(0.1_f64),
            Some("0.1".to_string()),
        ),
        (
            r#"1.5e0"#,
            None,
            Some(2_i64),
            Some(1.5_f64),
            Some("1.5".to_string()),
        ),
        (
            r#""true""#,
            Some(true),
            None,
            None,
            Some("true".to_string()),
        ),
        (
            r#""false""#,
            Some(false),
            None,
            None,
            Some("false".to_string()),
        ),
        (r#""abcd""#, None, None, None, Some("abcd".to_string())),
        (
            r#""123.1""#,
            None,
            Some(123_i64),
            Some(123.1_f64),
            Some("123.1".to_string()),
        ),
        (
            r#""123.5""#,
            None,
            Some(124_i64),
            Some(123.5_f64),
            Some("123.5".to_string()),
        ),
        (
            r#""-1.5""#,
            None,
            Some(-2_i64),
            Some(-1.5_f64),
            Some("-1.5".to_string()),
        ),
        (
            r#""1.5e0""#,
            None,
            Some(2_i64),
            Some(1.5_f64),
            Some("1.5e0".to_string()),
        ),
        (
            r#""-1.5e0""#,
            None,
            Some(-2_i64),
            Some(-1.5_f64),
            Some("-1.5e0".to_string()),
        ),
    ];

    for (s, expect_bool, expect_i64, expect_f64, expect_str) in sources {
        let owned_jsonb = s.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();

        let res = raw_jsonb.to_bool();
        match expect_bool {
            Some(expect) => {
                assert!(res.is_ok());
                assert_eq!(res.unwrap(), expect);
            }
            None => assert!(res.is_err()),
        }
        let res = raw_jsonb.to_i64();
        match expect_i64 {
            Some(expect) => {
                assert!(res.is_ok());
                assert_eq!(res.unwrap(), expect);
            }
            None => assert!(res.is_err()),
        }
        let res = raw_jsonb.to_f64();
        match expect_f64 {
            Some(expect) => {
                assert!(res.is_ok());
                assert_eq!(res.unwrap(), expect);
            }
            None => assert!(res.is_err()),
        }
        let res = raw_jsonb.to_str();
        match expect_str {
            Some(expect) => {
                assert!(res.is_ok());
                assert_eq!(res.unwrap(), expect);
            }
            None => assert!(res.is_err()),
        }
    }
}

#[test]
fn test_to_string() {
    let sources = vec![
        (r#"null"#, r#"null"#),
        (r#"true"#, r#"true"#),
        (r#"false"#, r#"false"#),
        (r#"1234567"#, r#"1234567"#),
        (r#"-1234567"#, r#"-1234567"#),
        (r#"123.4567"#, r#"123.4567"#),
        (r#""abcdef""#, r#""abcdef""#),
        (r#""ab\n\"\uD83D\uDC8E测试""#, r#""ab\n\"💎测试""#),
        (r#""မြန်မာဘာသာ""#, r#""မြန်မာဘာသာ""#),
        (r#""⚠️✅❌""#, r#""⚠️✅❌""#),
        (r#"[1,2,3,4]"#, r#"[1,2,3,4]"#),
        (
            r#"["a","b",true,false,[1,2,3],{"a":"b"}]"#,
            r#"["a","b",true,false,[1,2,3],{"a":"b"}]"#,
        ),
        (
            r#"{"k1":"v1","k2":[1,2,3],"k3":{"a":"b"}}"#,
            r#"{"k1":"v1","k2":[1,2,3],"k3":{"a":"b"}}"#,
        ),
    ];
    for (s, expect) in sources {
        let owned_jsonb = s.parse::<OwnedJsonb>().unwrap();
        let raw_jsonb = owned_jsonb.as_raw();
        let res = raw_jsonb.to_string();
        assert_eq!(res, expect);
    }

    let extension_sources = vec![
        (Value::Binary(&[97, 98, 99]), r#""616263""#),
        (Value::Binary(&[]), r#""""#),
        (Value::Date(Date { value: 90570 }), r#""2217-12-22""#),
        (Value::Date(Date { value: -1 }), r#""1969-12-31""#),
        (
            Value::Timestamp(Timestamp {
                value: 190390000000,
            }),
            r#""1970-01-03 04:53:10.000000""#,
        ),
        (
            Value::Timestamp(Timestamp { value: 0 }),
            r#""1970-01-01 00:00:00.000000""#,
        ),
        (
            Value::TimestampTz(TimestampTz {
                offset: 8 * 3600,
                value: 190390000000,
            }),
            r#""1970-01-03 12:53:10.000000 +0800""#,
        ),
        (
            Value::TimestampTz(TimestampTz {
                offset: 90 * 60,
                value: 0,
            }),
            r#""1970-01-01 01:30:00.000000 +0130""#,
        ),
        (
            Value::Interval(Interval {
                months: 10,
                days: 20,
                micros: 300000000,
            }),
            r#""10 months 20 days 00:05:00""#,
        ),
        (
            Value::Interval(Interval {
                months: -14,
                days: -3,
                micros: -90000000,
            }),
            r#""-1 year -2 months -3 days -00:01:30""#,
        ),
        (
            Value::Interval(Interval {
                months: -25,
                days: -1,
                micros: 0,
            }),
            r#""-2 years -1 month -1 day""#,
        ),
        (
            Value::Interval(Interval {
                months: 0,
                days: -2,
                micros: 5_000_000,
            }),
            r#""-2 days 00:00:05""#,
        ),
        (
            Value::Interval(Interval {
                months: 0,
                days: 0,
                micros: 0,
            }),
            r#""00:00:00""#,
        ),
        (
            Value::Number(Number::Decimal128(Decimal128 {
                scale: 2,
                value: 1234,
            })),
            r#"12.34"#,
        ),
        (
            Value::Number(Number::Decimal64(Decimal64 {
                scale: 2,
                value: -765,
            })),
            r#"-7.65"#,
        ),
        (
            Value::Number(Number::Decimal256(Decimal256 {
                scale: 2,
                value: I256::new(981724),
            })),
            r#"9817.24"#,
        ),
        (
            Value::Array(vec![
                Value::Binary(&[97, 98, 99]),
                Value::Date(Date { value: 90570 }),
                Value::Timestamp(Timestamp {
                    value: 190390000000,
                }),
                Value::TimestampTz(TimestampTz {
                    offset: 8 * 3600,
                    value: 190390000000,
                }),
                Value::Interval(Interval {
                    months: 10,
                    days: 20,
                    micros: 300000000,
                }),
                Value::Number(Number::Decimal128(Decimal128 {
                    scale: 2,
                    value: 1234,
                })),
                Value::Number(Number::Decimal256(Decimal256 {
                    scale: 2,
                    value: I256::new(981724),
                })),
            ]),
            r#"["616263","2217-12-22","1970-01-03 04:53:10.000000","1970-01-03 12:53:10.000000 +0800","10 months 20 days 00:05:00",12.34,9817.24]"#,
        ),
        (
            Value::Object(BTreeMap::from([
                ("k1".to_string(), Value::Binary(&[97, 98, 99])),
                ("k2".to_string(), Value::Date(Date { value: 90570 })),
                (
                    "k3".to_string(),
                    Value::Timestamp(Timestamp {
                        value: 190390000000,
                    }),
                ),
                (
                    "k4".to_string(),
                    Value::TimestampTz(TimestampTz {
                        offset: 8 * 3600,
                        value: 190390000000,
                    }),
                ),
                (
                    "k5".to_string(),
                    Value::Interval(Interval {
                        months: 10,
                        days: 20,
                        micros: 300000000,
                    }),
                ),
                (
                    "k6".to_string(),
                    Value::Number(Number::Decimal128(Decimal128 {
                        scale: 2,
                        value: 1234,
                    })),
                ),
                (
                    "k7".to_string(),
                    Value::Number(Number::Decimal256(Decimal256 {
                        scale: 2,
                        value: I256::new(981724),
                    })),
                ),
            ])),
            r#"{"k1":"616263","k2":"2217-12-22","k3":"1970-01-03 04:53:10.000000","k4":"1970-01-03 12:53:10.000000 +0800","k5":"10 months 20 days 00:05:00","k6":12.34,"k7":9817.24}"#,
        ),
    ];

    for (v, expect) in extension_sources {
        let buf = v.to_vec();
        let raw_jsonb = RawJsonb::new(&buf);

        let res = raw_jsonb.to_string();
        assert_eq!(res, expect);
    }
}

/// Stored decimal bytes carry their scale as one byte, which need not be one
/// the crate's own encoders produce. Formatting such a number as text has to
/// produce text rather than panic. (`RawJsonb::to_string` takes the serde
/// path, which writes a decimal as a float.)
#[test]
fn test_decimal_bytes_with_any_scale_display() {
    // A scalar whose payload is a Decimal64: the NUMBER_DECIMAL tag, an i64
    // coefficient and a scale byte.
    let mut bytes = vec![0x20, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x0A, 0x70];
    bytes.extend_from_slice(&1i64.to_be_bytes());
    bytes.push(200);
    let owned = OwnedJsonb::from(bytes.clone());
    let number = owned.as_raw().as_number().unwrap().unwrap();
    assert_eq!(number.to_string(), format!("0.{}1", "0".repeat(199)));
    // The serde path is not allowed to panic either.
    let _ = owned.to_string();
    assert!(serde_json::to_string(&owned.as_raw()).is_ok());

    // The most negative coefficient.
    let n = bytes.len();
    bytes[n - 9..n - 1].copy_from_slice(&i64::MIN.to_be_bytes());
    bytes[n - 1] = 1;
    let owned = OwnedJsonb::from(bytes);
    assert_eq!(
        owned.as_raw().as_number().unwrap().unwrap().to_string(),
        "-922337203685477580.8"
    );
}

/// A JEntry describes up to 2^28 - 1 payload bytes. A longer value cannot be
/// stored; it has to be reported, not written with a length that spills into
/// the type code and reads back as another kind of value.
#[test]
fn test_value_too_large_for_the_format_is_an_error() {
    let text = "a".repeat(0x1000_0000);
    let error = Value::String(Cow::Borrowed(&text))
        .try_to_vec()
        .unwrap_err();
    assert!(error.to_string().contains("does not fit"), "{error}");

    let error = Value::Array(vec![Value::String(Cow::Borrowed(&text))])
        .try_to_vec()
        .unwrap_err();
    assert!(error.to_string().contains("does not fit"), "{error}");

    // A path built in Rust can hold such a literal; selecting it reports the
    // error instead of panicking.
    let path = JsonPath {
        paths: vec![Path::Expr(Box::new(Expr::Value(Box::new(
            PathValue::String(Cow::Borrowed(&text)),
        ))))],
    };
    let root: OwnedJsonb = "{}".parse().unwrap();
    let error = Selector::new(root.as_raw())
        .select_value(&path)
        .unwrap_err();
    assert!(error.to_string().contains("does not fit"), "{error}");
}

/// A timestamp with an offset orders by its UTC instant: an earlier instant
/// with a positive offset sorts before a later one in UTC.
#[test]
fn test_timestamp_tz_orders_by_instant() {
    let earlier_east = TimestampTz {
        offset: 8 * 3600,
        value: 0,
    };
    let later_utc = TimestampTz {
        offset: 0,
        value: 3_600_000_000,
    };
    assert_eq!(earlier_east.cmp(&later_utc), Ordering::Less);
    assert_eq!(later_utc.cmp(&earlier_east), Ordering::Greater);

    let earlier_bytes = Value::TimestampTz(earlier_east).to_vec();
    let later_bytes = Value::TimestampTz(later_utc).to_vec();
    let earlier = RawJsonb::new(&earlier_bytes);
    let later = RawJsonb::new(&later_bytes);
    assert_eq!(earlier.cmp(&later), Ordering::Less);
    assert_eq!(later.cmp(&earlier), Ordering::Greater);

    // The same instant in two zones stays distinct, adjacent in offset order.
    let utc = TimestampTz {
        offset: 0,
        value: 0,
    };
    let plus_one_hour = TimestampTz {
        offset: 3600,
        value: 0,
    };
    assert_eq!(utc.cmp(&plus_one_hour), Ordering::Less);
    assert_ne!(utc, plus_one_hour);
    assert_eq!(utc.cmp(&utc.clone()), Ordering::Equal);
}

/// `char` is one character, not one byte: a single non-ASCII character is a
/// valid `char`.
#[test]
fn test_deserialize_char_counts_characters() {
    for (json, expected) in [
        (r#""a""#, Some('a')),
        (r#""é""#, Some('é')),
        (r#""中""#, Some('中')),
        (r#""ab""#, None),
        (r#""""#, None),
    ] {
        let owned = json.parse::<OwnedJsonb>().unwrap();
        assert_eq!(
            from_raw_jsonb::<char>(&owned.as_raw()).ok(),
            expected,
            "{json}"
        );
    }
}

/// A malformed header claims up to 2^29 entries. The decoders must reject it
/// without first asking for room for that many: where memory is committed up
/// front, that allocation aborts the process instead of letting the malformed
/// input surface as an error.
#[test]
fn test_malformed_header_does_not_size_an_allocation() {
    // Array and object headers with the largest entry count, and no entries.
    let array = OwnedJsonb::from(vec![0x9F, 0xFF, 0xFF, 0xFF]);
    assert!(matches!(
        from_raw_jsonb::<serde_json::Value>(&array.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    assert!(matches!(
        from_raw_jsonb::<Vec<u8>>(&array.as_raw()),
        Err(Error::InvalidJsonb)
    ));

    let object = OwnedJsonb::from(vec![0x5F, 0xFF, 0xFF, 0xFF]);
    let error = serde_json::to_string(&object.as_raw()).unwrap_err();
    assert_eq!(error.to_string(), "Invalid jsonb");
    assert!(matches!(
        from_raw_jsonb::<serde_json::Value>(&object.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    // Looking up a key reserves nothing; it fails on the first JEntry read.
    assert!(matches!(
        object.as_raw().get_by_name("k", false),
        Err(Error::InvalidEOF)
    ));

    // A JSONPath range must not be expanded to the claimed length either.
    let path = parse_json_path(b"$[0 to last]").unwrap();
    assert!(matches!(
        Selector::new(array.as_raw()).select_values(&path),
        Err(Error::InvalidJsonb)
    ));

    let largest = crate::largest_allocation();
    assert!(
        largest < 1 << 20,
        "decoding four malformed bytes asked for {largest} bytes at once"
    );
}

/// The three type bits of a JEntry name seven kinds; the eighth code is
/// malformed input, not an unreachable case.
#[test]
fn test_undefined_jentry_type_is_rejected() {
    // An array of one element whose JEntry has type code 0b111.
    let array = OwnedJsonb::from(vec![0x80, 0x00, 0x00, 0x01, 0x70, 0x00, 0x00, 0x00]);
    let raw = array.as_raw();
    assert!(matches!(raw.get_by_index(0), Err(Error::InvalidJsonb)));
    assert!(serde_json::to_string(&raw).is_err());

    // An object of one entry: header, key JEntry, value JEntry, then the key.
    let object = OwnedJsonb::from(vec![
        0x40, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x01, 0x70, 0x00, 0x00, 0x00, b'a',
    ]);
    let raw = object.as_raw();
    assert!(matches!(
        raw.get_by_name("a", false),
        Err(Error::InvalidJsonb)
    ));
    assert!(serde_json::to_string(&raw).is_err());
}

/// serde skips any value it is not given a type for: the unknown keys of a
/// derived struct, `#[serde(skip_deserializing)]` fields, and `IgnoredAny`.
#[test]
fn test_deserialize_skips_unknown_keys() {
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct Person {
        name: String,
        age: u32,
    }

    let owned = r#"{"name":"Alice","age":20,"extra":[1,{"k":null}]}"#
        .parse::<OwnedJsonb>()
        .unwrap();
    assert_eq!(
        from_raw_jsonb::<Person>(&owned.as_raw()).unwrap(),
        Person {
            name: "Alice".to_string(),
            age: 20,
        }
    );
    let skipped = from_raw_jsonb::<serde::de::IgnoredAny>(&owned.as_raw()).unwrap();
    assert_eq!(skipped, serde::de::IgnoredAny);
}

/// A persisted value whose payload is cut short still has JEntries that claim
/// the full length. `RawJsonb::new` takes such bytes, so the decoders have to
/// fail with an error rather than panic.
#[test]
fn test_truncated_payload_is_rejected() {
    // A scalar header and its JEntry occupy the first eight bytes.
    for json in [r#""abcdef""#, "1.5"] {
        let full = json.parse::<OwnedJsonb>().unwrap().to_vec();
        for cut in 8..full.len() {
            let raw = RawJsonb::new(&full[..cut]);
            assert!(
                matches!(
                    from_raw_jsonb::<serde_json::Value>(&raw),
                    Err(Error::InvalidJsonb)
                ),
                "{json} cut to {cut} bytes"
            );
        }
    }
}

/// Nested container deserializers (`seq`, `map`, `struct`, `enum`) must verify
/// that `current_jentry` is a `CONTAINER_TAG` instead of blindly reading a
/// header from a scalar payload or from the next sibling element.
#[test]
fn test_deserialize_nested_containers_reject_non_container_jentries() {
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct Inner {
        k: bool,
    }

    #[derive(serde::Deserialize, Debug, PartialEq)]
    enum TaggedEnum {
        Unit,
        #[serde(rename = "k")]
        K(bool),
        Seq(Vec<i32>),
        Map(BTreeMap<String, i32>),
        Tuple(i32, String),
        Struct {
            x: i32,
        },
    }

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct OuterMap {
        a: BTreeMap<String, bool>,
    }

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct OuterStruct {
        a: Inner,
    }

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct OuterEnum {
        a: TaggedEnum,
    }

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct OuterSeq {
        a: Vec<i32>,
    }

    // Valid JSON string whose raw UTF-8 bytes match an encoded JSONB object `{"k": true}`:
    // 0x40000001 (OBJECT len=1), 0x10000001 (STRING len=1), 0x40000000 (TRUE), b'k'.
    let smuggled_obj =
        r#"{"a":"\u0040\u0000\u0000\u0001\u0010\u0000\u0000\u0001\u0040\u0000\u0000\u0000k"}"#
            .parse::<OwnedJsonb>()
            .unwrap();
    assert!(matches!(
        from_raw_jsonb::<OuterMap>(&smuggled_obj.as_raw()),
        Err(Error::UnexpectedType)
    ));
    assert!(matches!(
        from_raw_jsonb::<OuterStruct>(&smuggled_obj.as_raw()),
        Err(Error::UnexpectedType)
    ));
    assert!(matches!(
        from_raw_jsonb::<OuterEnum>(&smuggled_obj.as_raw()),
        Err(Error::UnexpectedType)
    ));

    // A string key whose bytes match an empty OBJECT header must not deserialize as a map key.
    let smuggled_key = r#"{"@\u0000\u0000\u0000":1}"#.parse::<OwnedJsonb>().unwrap();
    assert!(matches!(
        from_raw_jsonb::<BTreeMap<BTreeMap<String, i32>, i32>>(&smuggled_key.as_raw()),
        Err(Error::UnexpectedType)
    ));

    // Zero-byte scalars before a sibling container must not steal the sibling's header.
    for json in ["[null,[1,2]]", "[true,[1,2]]", "[false,[1,2]]"] {
        let owned = json.parse::<OwnedJsonb>().unwrap();
        assert!(
            matches!(
                from_raw_jsonb::<(Vec<i32>,)>(&owned.as_raw()),
                Err(Error::UnexpectedType)
            ),
            "{json}"
        );
    }
    let null_before_obj = r#"[null,{"k":true}]"#.parse::<OwnedJsonb>().unwrap();
    assert!(matches!(
        from_raw_jsonb::<(BTreeMap<String, bool>,)>(&null_before_obj.as_raw()),
        Err(Error::UnexpectedType)
    ));
    let null_before_enum = r#"[null,{"Unit":null}]"#.parse::<OwnedJsonb>().unwrap();
    assert!(matches!(
        from_raw_jsonb::<(TaggedEnum,)>(&null_before_enum.as_raw()),
        Err(Error::UnexpectedType)
    ));
    let bool_before_seq = "[true,[1,2]]".parse::<OwnedJsonb>().unwrap();
    assert!(matches!(
        from_raw_jsonb::<(Option<Vec<i32>>, Vec<i32>)>(&bool_before_seq.as_raw()),
        Err(Error::UnexpectedType)
    ));

    // All scalar JEntry tags inside an object must report UnexpectedType for container fields.
    let scalars = [
        Value::Null,
        Value::Bool(false),
        Value::Bool(true),
        Value::Number(Number::Int64(7)),
        Value::String(Cow::Borrowed("hi")),
        Value::Binary(b"abcd"),
    ];
    for scalar in scalars {
        let mut obj = BTreeMap::new();
        obj.insert("a".to_string(), scalar);
        let bytes = Value::Object(obj).to_vec();
        let raw = RawJsonb::new(&bytes);
        assert!(matches!(
            from_raw_jsonb::<OuterSeq>(&raw),
            Err(Error::UnexpectedType)
        ));
        assert!(matches!(
            from_raw_jsonb::<OuterMap>(&raw),
            Err(Error::UnexpectedType)
        ));
        assert!(matches!(
            from_raw_jsonb::<OuterEnum>(&raw),
            Err(Error::UnexpectedType)
        ));
    }

    // Undefined JEntry type code (0b111) inside an array/object must report InvalidJsonb.
    let undefined_in_array = OwnedJsonb::from(vec![0x80, 0x00, 0x00, 0x01, 0x70, 0x00, 0x00, 0x00]);
    assert!(matches!(
        from_raw_jsonb::<Vec<Vec<i32>>>(&undefined_in_array.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    assert!(matches!(
        from_raw_jsonb::<Vec<BTreeMap<String, i32>>>(&undefined_in_array.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    assert!(matches!(
        from_raw_jsonb::<Vec<TaggedEnum>>(&undefined_in_array.as_raw()),
        Err(Error::InvalidJsonb)
    ));

    // A malformed CONTAINER_TAG with length < 4 must not steal the following sibling container.
    let short_container_before_sibling = OwnedJsonb::from(vec![
        0x80, 0x00, 0x00, 0x02, // ARRAY len=2
        0x50, 0x00, 0x00, 0x00, // elem 0: CONTAINER len=0 (invalid)
        0x50, 0x00, 0x00, 0x04, // elem 1: CONTAINER len=4
        0x80, 0x00, 0x00, 0x00, // elem 1 payload: empty ARRAY
    ]);
    assert!(matches!(
        from_raw_jsonb::<(Vec<i32>,)>(&short_container_before_sibling.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    assert!(matches!(
        from_raw_jsonb::<serde_json::Value>(&short_container_before_sibling.as_raw()),
        Err(Error::InvalidJsonb)
    ));

    // Enum variants must also reject undefined JEntry tags and malformed container headers.
    let enum_undefined_unit = OwnedJsonb::from(vec![
        0x40, 0x00, 0x00, 0x01, // OBJECT len=1
        0x10, 0x00, 0x00, 0x04, // key: STRING len=4
        0x70, 0x00, 0x00, 0x00, // value: undefined tag 0b111
        b'U', b'n', b'i', b't',
    ]);
    assert!(matches!(
        from_raw_jsonb::<TaggedEnum>(&enum_undefined_unit.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    let enum_invalid_struct_header = OwnedJsonb::from(vec![
        0x40, 0x00, 0x00, 0x01, // OBJECT len=1
        0x10, 0x00, 0x00, 0x06, // key: STRING len=6
        0x50, 0x00, 0x00, 0x04, // value: CONTAINER len=4
        b'S', b't', b'r', b'u', b'c', b't', 0xE0, 0x00, 0x00, 0x00, // invalid header tag
    ]);
    assert!(matches!(
        from_raw_jsonb::<TaggedEnum>(&enum_invalid_struct_header.as_raw()),
        Err(Error::InvalidJsonb)
    ));

    // Option<container> must preserve current_jentry across the null check.
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct OuterOptMap {
        a: Option<BTreeMap<String, bool>>,
    }
    assert!(matches!(
        from_raw_jsonb::<OuterOptMap>(&smuggled_obj.as_raw()),
        Err(Error::UnexpectedType)
    ));
    let opt_present = r#"{"a":{"k":true}}"#.parse::<OwnedJsonb>().unwrap();
    assert_eq!(
        from_raw_jsonb::<OuterOptMap>(&opt_present.as_raw()).unwrap(),
        OuterOptMap {
            a: Some(BTreeMap::from([("k".to_string(), true)])),
        }
    );
    let opt_null = r#"{"a":null}"#.parse::<OwnedJsonb>().unwrap();
    assert_eq!(
        from_raw_jsonb::<OuterOptMap>(&opt_null.as_raw()).unwrap(),
        OuterOptMap { a: None }
    );

    // Nested tuple with extra elements must not silently drop trailing elements or corrupt siblings.
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct WithTuple {
        a: (i32,),
        b: i32,
    }
    let extra_tuple_elem = r#"{"a":[1,2],"b":3}"#.parse::<OwnedJsonb>().unwrap();
    assert!(matches!(
        from_raw_jsonb::<WithTuple>(&extra_tuple_elem.as_raw()),
        Err(Error::InvalidJsonb)
    ));
    let extra_enum_tuple = r#"{"Tuple":[1,"x",99]}"#.parse::<OwnedJsonb>().unwrap();
    assert!(matches!(
        from_raw_jsonb::<TaggedEnum>(&extra_enum_tuple.as_raw()),
        Err(Error::InvalidJsonb)
    ));

    // Valid nested containers, options, and all enum variants must still deserialize cleanly.
    let null_option_seq = "[null,[1,2]]".parse::<OwnedJsonb>().unwrap();
    assert_eq!(
        from_raw_jsonb::<(Option<Vec<i32>>, Vec<i32>)>(&null_option_seq.as_raw()).unwrap(),
        (None, vec![1, 2])
    );
    let nested_vecs = "[[],[1,2],[]]".parse::<OwnedJsonb>().unwrap();
    assert_eq!(
        from_raw_jsonb::<Vec<Vec<i32>>>(&nested_vecs.as_raw()).unwrap(),
        vec![vec![], vec![1, 2], vec![]]
    );
    let nested_enums = r#"[{"Unit":null},{"k":true},{"Seq":[1,2]},{"Map":{"m":3}},{"Tuple":[4,"ok"]},{"Struct":{"x":5}}]"#
        .parse::<OwnedJsonb>()
        .unwrap();
    assert_eq!(
        from_raw_jsonb::<Vec<TaggedEnum>>(&nested_enums.as_raw()).unwrap(),
        vec![
            TaggedEnum::Unit,
            TaggedEnum::K(true),
            TaggedEnum::Seq(vec![1, 2]),
            TaggedEnum::Map(BTreeMap::from([("m".to_string(), 3)])),
            TaggedEnum::Tuple(4, "ok".to_string()),
            TaggedEnum::Struct { x: 5 },
        ]
    );
}

/// Out-of-range Date / TimestampTz offsets in raw JSONB must be rejected as
/// malformed extensions instead of panicking during Display, and Interval
/// Display must not overflow on i32::MIN / i64::MIN.
#[test]
fn test_extension_bounds_and_display_do_not_panic() {
    // Helper to wrap a raw extension payload as a scalar JSONB value.
    let wrap_ext = |payload: &[u8]| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + payload.len());
        bytes.extend_from_slice(&0x2000_0000_u32.to_be_bytes()); // SCALAR_CONTAINER_TAG
        bytes.extend_from_slice(&(0x6000_0000_u32 | payload.len() as u32).to_be_bytes()); // EXTENSION_TAG
        bytes.extend_from_slice(payload);
        bytes
    };

    // Out-of-range Date payloads (4_000_000 and i32::MIN).
    for days in [4_000_000_i32, i32::MIN] {
        let mut payload = vec![0x10_u8]; // EXTENSION_DATE
        payload.extend_from_slice(&days.to_be_bytes());
        let bytes = wrap_ext(&payload);
        let raw = RawJsonb::new(&bytes);
        assert_eq!(
            raw.try_to_string().unwrap_err().to_string(),
            Error::InvalidJsonbExtension.to_string()
        );
        assert!(matches!(
            from_raw_jsonb::<String>(&raw),
            Err(Error::InvalidJsonbExtension)
        ));
        assert!(serde_json::to_string(&raw).is_err());
        let _ = raw.to_string();
    }

    // Legacy 9-byte TimestampTz payloads with out-of-range hour offsets (26 and -26).
    for hours in [26_i8, -26_i8] {
        let mut payload = vec![0x30_u8]; // EXTENSION_TIMESTAMP_TZ
        payload.extend_from_slice(&0_i64.to_be_bytes());
        payload.push(hours as u8);
        let bytes = wrap_ext(&payload);
        let raw = RawJsonb::new(&bytes);
        assert_eq!(
            raw.try_to_string().unwrap_err().to_string(),
            Error::InvalidJsonbExtension.to_string()
        );
        assert!(matches!(
            from_raw_jsonb::<String>(&raw),
            Err(Error::InvalidJsonbExtension)
        ));
        assert!(serde_json::to_string(&raw).is_err());
        let _ = raw.to_string();
    }

    // 12-byte TimestampTz payloads with out-of-range second offsets (i32::MAX and i32::MIN).
    for offset in [i32::MAX, i32::MIN] {
        let mut payload = vec![0x30_u8]; // EXTENSION_TIMESTAMP_TZ
        payload.extend_from_slice(&0_i64.to_be_bytes());
        payload.extend_from_slice(&offset.to_be_bytes());
        let bytes = wrap_ext(&payload);
        let raw = RawJsonb::new(&bytes);
        assert_eq!(
            raw.try_to_string().unwrap_err().to_string(),
            Error::InvalidJsonbExtension.to_string()
        );
        assert!(matches!(
            from_raw_jsonb::<String>(&raw),
            Err(Error::InvalidJsonbExtension)
        ));
        assert!(serde_json::to_string(&raw).is_err());
        let _ = raw.to_string();
    }

    // Direct Display on Date / TimestampTz with extreme public field values clamps instead of panicking.
    assert_eq!(Date { value: -4_371_587 }.to_string(), "-009999-01-01");
    assert_eq!(Date { value: 2_932_896 }.to_string(), "9999-12-31");
    assert_eq!(Date { value: i32::MIN }.to_string(), "-009999-01-01");
    assert_eq!(Date { value: i32::MAX }.to_string(), "9999-12-31");
    let _ = TimestampTz {
        offset: i32::MAX,
        value: i64::MAX,
    }
    .to_string();
    let _ = TimestampTz {
        offset: i32::MIN,
        value: i64::MIN,
    }
    .to_string();

    // Interval Display must not overflow on i32::MIN / i64::MIN.
    let min_interval = Interval {
        months: i32::MIN,
        days: i32::MIN,
        micros: i64::MIN,
    };
    let expected = "-178956970 years -8 months -2147483648 days -2562047788:00:54.775808";
    assert_eq!(min_interval.to_string(), expected);
    let interval_bytes = Value::Interval(min_interval).to_vec();
    assert_eq!(
        RawJsonb::new(&interval_bytes).try_to_string().unwrap(),
        format!("\"{expected}\"")
    );
}
