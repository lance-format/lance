// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use jni::{
    JNIEnv,
    objects::{JClass, JObject, JString, JValue},
};
use lance::index::scalar::load_named_fts_tokenizer_params;
use lance_index::scalar::{InvertedIndexParams, inverted::query::try_collect_query_tokens};

use crate::{
    block_on,
    blocking_dataset::clone_dataset,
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
        let params = serde_json::from_str(&params.extract(&mut env)?)
            .map_err(|err| Error::input_error(err.to_string()))?;
        tokenize(&mut env, text, params)
    });
    ok_or_throw!(env, result)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeTokenize<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    index_name: JString,
    text: JString,
) -> JObject<'local> {
    let result = catch_panic("tokenizing a query with a full-text index", || {
        let dataset = clone_dataset(&mut env, &java_dataset)?;
        let index_name = index_name.extract(&mut env)?;
        let params = block_on(load_named_fts_tokenizer_params(&dataset.inner, &index_name))?;
        tokenize(&mut env, text, params)
    });
    ok_or_throw!(env, result)
}

fn tokenize<'local>(
    env: &mut JNIEnv<'local>,
    text: JString,
    params: InvertedIndexParams,
) -> Result<JObject<'local>> {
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
