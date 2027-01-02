// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::OnceLock;

use jni::JNIEnv;
use jni::errors::{Error, Result};
use jni::objects::{JClass, JMethodID, JObject, JValueOwned, WeakRef};
use jni::signature::{ReturnType, TypeSignature};

/// A no-argument instance method. Never pin an application class loader.
pub(crate) struct Getter {
    name: &'static str,
    signature: &'static str,
    resolved: OnceLock<(WeakRef, JMethodID, ReturnType)>,
}

impl Getter {
    pub(crate) const fn new(name: &'static str, signature: &'static str) -> Self {
        Self {
            name,
            signature,
            resolved: OnceLock::new(),
        }
    }

    pub(crate) fn call<'a>(&self, env: &mut JNIEnv<'a>, obj: &JObject) -> Result<JValueOwned<'a>> {
        if obj.is_null() {
            return env.call_method(obj, self.name, self.signature, &[]);
        }
        let (class, method, ret) = match self.resolved.get() {
            Some(resolved) => resolved,
            None => {
                // Resolve before entering OnceLock so a failed lookup is retryable.
                let signature = TypeSignature::from_str(self.signature)?;
                if !signature.args.is_empty() {
                    return Err(Error::InvalidArgList(signature));
                }
                let local = env.auto_local(env.get_object_class(obj)?);
                let id = env.get_method_id(&local, self.name, self.signature)?;
                let weak = env
                    .new_weak_ref(&local)?
                    .ok_or(Error::NullPtr("NewWeakGlobalRef"))?;
                self.resolved.get_or_init(|| (weak, id, signature.ret))
            }
        };

        // Different subclasses or class loaders can reach the same conversion.
        if let Some(local) = class.upgrade_local(env)? {
            let class = env.auto_local(JClass::from(local));
            if env.is_instance_of(obj, &class)? {
                // SAFETY: the non-null receiver implements the live cached class,
                // and this ID and return type came from the same zero-argument
                // signature. Virtual dispatch still invokes overrides.
                return unsafe { env.call_method_unchecked(obj, *method, ret.clone(), &[]) };
            }
        }
        env.call_method(obj, self.name, self.signature, &[])
    }
}

macro_rules! getter {
    ($name:expr, $sig:expr) => {{
        static GETTER: $crate::getter::Getter = $crate::getter::Getter::new($name, $sig);
        &GETTER
    }};
}
