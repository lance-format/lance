// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use jni::{
    JNIEnv,
    objects::{JClass, JObject, JString, JValue},
};
use lance_index::scalar::{InvertedIndexParams, inverted::query::try_collect_query_tokens};

use crate::{
    error::{Error, Result, catch_panic},
    traits::FromJString,
};

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_index_scalar_FtsTokenizer_nativeTokenize<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass,
    text: JString,
    params: JString,
) -> JObject<'local> {
    let result = catch_panic("tokenizing a full-text query", || {
        tokenize(&mut env, text, params)
    });
    ok_or_throw!(env, result)
}

fn tokenize<'local>(
    env: &mut JNIEnv<'local>,
    text: JString,
    params: JString,
) -> Result<JObject<'local>> {
    let params: InvertedIndexParams = serde_json::from_str(&params.extract(env)?)
        .map_err(|err| Error::input_error(err.to_string()))?;
    let mut tokenizer = params.build()?;
    let tokens = try_collect_query_tokens(&text.extract(env)?, &mut tokenizer)?;

    let list = env.new_object("java/util/ArrayList", "()V", &[])?;
    let token_class = env.find_class("org/lance/index/scalar/FtsToken")?;
    for i in 0..tokens.len() {
        let text = env.new_string(tokens.get_token(i))?;
        let text = env.auto_local(text);
        let token = env.new_object(
            &token_class,
            "(Ljava/lang/String;J)V",
            &[
                JValue::Object(&text),
                JValue::Long(tokens.position(i).into()),
            ],
        )?;
        let token = env.auto_local(token);
        env.call_method(
            &list,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&token)],
        )?;
    }
    Ok(list)
}
