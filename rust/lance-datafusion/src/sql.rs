// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! SQL Parser utility

use std::any::TypeId;

use datafusion::sql::sqlparser::{
    ast::Expr,
    dialect::{Dialect, GenericDialect},
    keywords::Keyword,
    parser::{Parser, ParserError},
    tokenizer::{Token, Tokenizer},
};

use lance_core::{Error, Result};
#[derive(Debug, Default)]
struct LanceDialect(GenericDialect);

impl LanceDialect {
    fn new() -> Self {
        Self(GenericDialect {})
    }
}

impl Dialect for LanceDialect {
    fn dialect(&self) -> TypeId {
        self.0.dialect()
    }

    fn is_identifier_start(&self, ch: char) -> bool {
        self.0.is_identifier_start(ch)
    }

    fn is_identifier_part(&self, ch: char) -> bool {
        self.0.is_identifier_part(ch)
    }

    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        ch == '`'
    }

    fn supports_bitwise_shift_operators(&self) -> bool {
        self.0.supports_bitwise_shift_operators()
    }

    /// Parse `x -> body` as a lambda, for
    /// `array_any_match(list, x -> x.a = 1 AND x.b > 2)`, which the planner
    /// rewrites to `any_element`.
    ///
    /// Without this, `->` is the JSON arrow operator, which Lance rejects
    /// anyway, so no accepted filter changes meaning. `->>` is unaffected.
    fn supports_lambda_functions(&self) -> bool {
        true
    }

    /// Parse the right operand of `IS [NOT] DISTINCT FROM` no more loosely than `IS`.
    ///
    /// sqlparser parses a whole expression there, so `a IS DISTINCT FROM b AND c`
    /// would mean `a IS DISTINCT FROM (b AND c)`. sqlparser 0.63 fixes this, and this
    /// override can go once Lance uses it.
    fn parse_infix(
        &self,
        parser: &mut Parser,
        expr: &Expr,
        precedence: u8,
    ) -> Option<std::result::Result<Expr, ParserError>> {
        use Keyword::{DISTINCT, FROM, IS, NOT};
        let distinct = if parser.parse_keywords(&[IS, DISTINCT, FROM]) {
            Expr::IsDistinctFrom
        } else if parser.parse_keywords(&[IS, NOT, DISTINCT, FROM]) {
            Expr::IsNotDistinctFrom
        } else {
            return None;
        };
        let right = parser.parse_subexpr(precedence);
        Some(right.map(|right| distinct(Box::new(expr.clone()), Box::new(right))))
    }
}

/// Parse sql filter to Expression.
///
/// The filter must be exactly one expression, optionally ended by `;`: trailing
/// clauses such as `LIMIT 1` are rejected rather than ignored.
pub(crate) fn parse_sql_filter(filter: &str) -> Result<Expr> {
    parse_one_expression(filter, "Error parsing filter")
}

/// Parse a SQL value expression, such as a projection or an update assignment.
///
/// Like a filter, it must be exactly one expression, optionally ended by `;`. A
/// trailing `WHERE id = 1` would otherwise be dropped and the expression applied
/// to every row.
pub(crate) fn parse_sql_expr(expr: &str) -> Result<Expr> {
    parse_one_expression(expr, "Expression is not valid")
}

fn parse_one_expression(sql: &str, error_prefix: &str) -> Result<Expr> {
    let dialect = LanceDialect::new();
    let mut parser = Parser::new(&dialect).with_tokens(tokenize(&dialect, sql)?);
    let expr = parser
        .parse_expr()
        .map_err(|e| Error::invalid_input(format!("{error_prefix}: {sql} ({e})")))?;
    while parser.consume_token(&Token::SemiColon) {}
    let trailing = parser.next_token().token;
    if trailing != Token::EOF {
        return Err(Error::invalid_input(format!(
            "{error_prefix}: {sql} (expected one expression, found {trailing} after it)"
        )));
    }
    Ok(expr)
}

fn tokenize(dialect: &LanceDialect, sql: &str) -> Result<Vec<Token>> {
    // Hack to allow == as equals
    // This is used to parse PyArrow expressions from strings.
    // See: https://github.com/sqlparser-rs/sqlparser-rs/pull/815#issuecomment-1450714278
    let mut tokenizer = Tokenizer::new(dialect, sql);
    let mut tokens = Vec::new();
    let mut token_iter = tokenizer
        .tokenize()
        .map_err(|e| Error::invalid_input(format!("Error tokenizing statement: {sql} ({e})")))?
        .into_iter();
    let Some(mut prev_token) = token_iter.next() else {
        return Ok(tokens);
    };
    for next_token in token_iter {
        if let (Token::Eq, Token::Eq) = (&prev_token, &next_token) {
            continue; // skip second equals
        }
        let token = std::mem::replace(&mut prev_token, next_token);
        tokens.push(token);
    }
    tokens.push(prev_token);
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::sql::sqlparser::{
        ast::{
            BinaryOperator, FunctionArg, FunctionArgExpr, FunctionArguments, Ident, Value,
            ValueWithSpan,
        },
        tokenizer::Span,
    };
    use rstest::rstest;

    #[test]
    fn test_double_equal() {
        let expr = parse_sql_filter("a == b").unwrap();
        assert_eq!(
            Expr::BinaryOp {
                left: Box::new(Expr::Identifier(Ident::new("a"))),
                op: BinaryOperator::Eq,
                right: Box::new(Expr::Identifier(Ident::new("b")))
            },
            expr
        );
    }

    #[rstest]
    #[case::limit("a > 0 LIMIT 1", "found LIMIT after it")]
    #[case::order_by("a > 0 ORDER BY a", "found ORDER after it")]
    #[case::group_by("a > 0 GROUP BY a", "found GROUP after it")]
    #[case::second_expression("a > 0, b > 0", "found , after it")]
    #[case::second_statement("a > 0; b > 0", "found b after it")]
    #[case::empty("", "found: EOF")]
    fn test_filter_must_be_one_expression(#[case] filter: &str, #[case] found: &str) {
        let err = parse_sql_filter(filter).unwrap_err();
        let message = err.to_string();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && message.contains(&format!("filter: {filter} ("))
                && message.contains(found),
            "{err}"
        );
    }

    #[rstest]
    #[case::where_clause("a + 1 WHERE b = 2", "found WHERE after it")]
    #[case::limit("a + 1 LIMIT 1", "found LIMIT after it")]
    #[case::order_by("a + 1 ORDER BY b", "found ORDER after it")]
    #[case::from("a + 1 FROM t WHERE b = 2", "found FROM after it")]
    #[case::second_expression("a + 1, b", "found , after it")]
    #[case::second_statement("a + 1; b", "found b after it")]
    #[case::alias("a + 1 AS b", "found AS after it")]
    #[case::distinct("DISTINCT a", "found a after it")]
    fn test_expr_must_be_one_expression(#[case] sql: &str, #[case] found: &str) {
        let err = parse_sql_expr(sql).unwrap_err();
        let message = err.to_string();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && message.contains(&format!("Expression is not valid: {sql} ("))
                && message.contains(found),
            "{err}"
        );
    }

    #[rstest]
    #[case::semicolon("a + 1;")]
    #[case::comment("a + 1 -- next")]
    fn test_expr_may_end_with_semicolon_or_comment(#[case] sql: &str) {
        assert_eq!(
            parse_sql_expr(sql).unwrap(),
            parse_sql_expr("a + 1").unwrap()
        );
    }

    #[rstest]
    #[case::semicolon("a > 0;")]
    #[case::semicolons("a > 0 ; ;")]
    fn test_filter_may_end_with_semicolons(#[case] filter: &str) {
        assert_eq!(
            parse_sql_filter(filter).unwrap(),
            parse_sql_filter("a > 0").unwrap()
        );
    }

    #[test]
    fn test_like() {
        let expr = parse_sql_filter("a LIKE 'abc%'").unwrap();
        assert_eq!(
            Expr::Like {
                negated: false,
                expr: Box::new(Expr::Identifier(Ident::new("a"))),
                pattern: Box::new(Expr::Value(ValueWithSpan {
                    value: Value::SingleQuotedString("abc%".to_string()),
                    span: Span::empty(),
                })),
                escape_char: None,
                any: false,
            },
            expr
        );
    }

    #[rstest]
    #[case::bare_parameter("array_any_match(dets, d -> d.label = 'car' AND d.confidence > 0.9)")]
    #[case::parenthesized_parameter(
        "array_any_match(dets, (d) -> d.label = 'car' AND d.confidence > 0.9)"
    )]
    fn test_lambda_argument(#[case] filter: &str) {
        let Expr::Function(function) = parse_sql_filter(filter).unwrap() else {
            panic!("{filter} did not parse as a function call");
        };
        let FunctionArguments::List(args) = &function.args else {
            panic!("{filter} has no argument list");
        };
        let [
            _,
            FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Lambda(lambda))),
        ] = args.args.as_slice()
        else {
            panic!(
                "{filter}: the second argument is not a lambda: {:?}",
                args.args
            );
        };
        // The whole conjunction belongs to the lambda body, not to an outer AND.
        assert!(
            matches!(
                lambda.body.as_ref(),
                Expr::BinaryOp {
                    op: BinaryOperator::And,
                    ..
                }
            ),
            "{filter}: the body is {:?}",
            lambda.body
        );
    }

    #[test]
    fn test_long_json_arrow_is_not_a_lambda() {
        let expr = parse_sql_filter("a ->> 'b' = 'c'").unwrap();
        assert!(!format!("{expr:?}").contains("Lambda"), "{expr:?}");
    }

    #[test]
    fn test_quoted_ident() {
        // CUBE is a SQL keyword, so it must be quoted.
        let expr = parse_sql_filter("`a:Test_Something` == `CUBE`").unwrap();
        assert_eq!(
            Expr::BinaryOp {
                left: Box::new(Expr::Identifier(Ident::with_quote('`', "a:Test_Something"))),
                op: BinaryOperator::Eq,
                right: Box::new(Expr::Identifier(Ident::with_quote('`', "CUBE")))
            },
            expr
        );

        let expr = parse_sql_filter("`outer field`.`inner field` == 1").unwrap();
        assert_eq!(
            Expr::BinaryOp {
                left: Box::new(Expr::CompoundIdentifier(vec![
                    Ident::with_quote('`', "outer field"),
                    Ident::with_quote('`', "inner field")
                ])),
                op: BinaryOperator::Eq,
                right: Box::new(Expr::Value(ValueWithSpan {
                    value: Value::Number("1".to_string(), false),
                    span: Span::empty(),
                })),
            },
            expr
        );
    }
}
