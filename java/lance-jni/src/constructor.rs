// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::OnceLock;

use jni::JNIEnv;
use jni::errors::{Error, Result};
use jni::objects::{JClass, JMethodID, JObject, JValue, WeakRef};
use jni::signature::{JavaType, Primitive, ReturnType, TypeSignature};

/// Cache only a weak class reference so the defining class loader can be collected.
/// A live local class reference protects the method ID for the duration of each call.
pub(crate) struct Constructor {
    class: &'static str,
    signature: &'static str,
    resolved: OnceLock<(WeakRef, JMethodID, TypeSignature)>,
}

impl Constructor {
    pub(crate) const fn new(class: &'static str, signature: &'static str) -> Self {
        Self {
            class,
            signature,
            resolved: OnceLock::new(),
        }
    }

    pub(crate) fn create<'a, const N: usize>(
        &self,
        env: &mut JNIEnv<'a>,
        args: &[JValue; N],
    ) -> Result<JObject<'a>> {
        let (class, method, signature) = match self.resolved.get() {
            Some(resolved) => resolved,
            None => {
                // Resolve outside the lock: class initialization can re-enter JNI. Failed
                // lookups propagate the original exception and leave the slot retryable.
                let signature = TypeSignature::from_str(self.signature)?;
                if signature.ret != ReturnType::Primitive(Primitive::Void) {
                    return Err(Error::InvalidCtorReturn);
                }
                let local = env.find_class(self.class)?;
                let class = env.auto_local(local);
                let method = env.get_method_id(&class, "<init>", self.signature)?;
                let weak = env
                    .new_weak_ref(&class)?
                    .ok_or(Error::NullPtr("NewWeakGlobalRef"))?;
                self.resolved.get_or_init(|| (weak, method, signature))
            }
        };
        let Some(local) = class.upgrade_local(env)? else {
            // Never use an ID after the defining class has been unloaded.
            return env.new_object(self.class, self.signature, args);
        };
        let class = env.auto_local(JClass::from(local));
        // Preserve JNIEnv::new_object's checks, including primitive widths.
        if signature.args.len() != N
            || !signature.args.iter().zip(args).all(|(ty, arg)| match ty {
                JavaType::Primitive(p) => arg.primitive_type() == Some(*p),
                JavaType::Object(_) | JavaType::Array(_) => arg.primitive_type().is_none(),
                JavaType::Method(_) => false,
            })
        {
            return Err(Error::InvalidArgList(signature.clone()));
        }
        let raw = args.each_ref().map(|arg| arg.as_jni());
        // SAFETY: the class and constructor ID were resolved together from the same
        // signature checked above. All arguments are live for this call.
        unsafe { env.new_object_unchecked(&class, *method, &raw) }
    }
}

// Static initialization requires both the class and signature to be compile-time constants.
macro_rules! cached_object {
    ($env:expr, $class:expr, $sig:expr, $args:expr $(,)?) => {{
        static CTOR: $crate::constructor::Constructor =
            $crate::constructor::Constructor::new($class, $sig);
        CTOR.create($env, $args)
    }};
}
