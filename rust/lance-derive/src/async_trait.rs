// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A drop-in `#[async_trait]` that compiles faster for `impl Trait for Type` blocks.
//!
//! `async_trait` expands each method with `where 'life0: 'async_trait` bounds. rustc
//! caches an auto-trait proof globally only when no such bounds are in scope, so each
//! method redoes the `Send` proof for everything its future holds. This macro moves each
//! method body into a function that has one lifetime and no where-clauses, where the
//! proof is cached. The trait method becomes a plain function returning that future, so
//! a call still allocates once. Anything the macro does not handle is passed to
//! `async_trait` unchanged. Remove it once rustc caches these proofs:
//! <https://github.com/rust-lang/rust/issues/157595>.

use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::{
    Attribute, FnArg, ImplItem, ImplItemFn, Item, ItemImpl, Lifetime, Meta, Pat, ReturnType, Type,
    TypeImplTrait, TypeReference, parse_quote,
};

const LIFETIME: &str = "'__shim";

pub fn expand_attribute(args: TokenStream2, input: TokenStream2) -> TokenStream2 {
    let passthrough = |item: TokenStream2| quote!(#[::async_trait::async_trait(#args)] #item);
    // `?Send` and other arguments keep async_trait's own expansion.
    if !args.is_empty() {
        return passthrough(input);
    }
    match syn::parse2::<Item>(input.clone()) {
        Ok(Item::Impl(item)) if item.trait_.is_some() => expand(item),
        _ => passthrough(input),
    }
}

/// Gives every elided lifetime in a signature type the shim's single lifetime.
///
/// `unsupported` is set for a type that cannot take one shared lifetime: a `&mut` whose
/// target itself borrows, since `&mut` is invariant in what it points to.
#[derive(Default)]
struct NameLifetimes {
    unsupported: bool,
}

impl VisitMut for NameLifetimes {
    fn visit_type_reference_mut(&mut self, reference: &mut TypeReference) {
        if reference.mutability.is_some() {
            let mut borrows = Borrows::default();
            borrows.visit_type(&reference.elem);
            self.unsupported |= borrows.0;
        }
        if reference.lifetime.is_none() {
            reference.lifetime = Some(Lifetime::new(LIFETIME, Span::call_site()));
        }
        syn::visit_mut::visit_type_reference_mut(self, reference);
    }

    fn visit_lifetime_mut(&mut self, lifetime: &mut Lifetime) {
        if lifetime.ident == "_" {
            *lifetime = Lifetime::new(LIFETIME, lifetime.span());
        }
    }
}

/// Gives each elided lifetime its own name, the way `async_trait` expands a signature.
#[derive(Default)]
struct FreshLifetimes {
    names: Vec<Lifetime>,
}

impl FreshLifetimes {
    fn next(&mut self) -> Lifetime {
        let lifetime = Lifetime::new(&format!("'life{}", self.names.len()), Span::call_site());
        self.names.push(lifetime.clone());
        lifetime
    }
}

impl VisitMut for FreshLifetimes {
    fn visit_type_reference_mut(&mut self, reference: &mut TypeReference) {
        if reference.lifetime.is_none() {
            reference.lifetime = Some(self.next());
        }
        syn::visit_mut::visit_type_reference_mut(self, reference);
    }

    fn visit_lifetime_mut(&mut self, lifetime: &mut Lifetime) {
        if lifetime.ident == "_" {
            *lifetime = self.next();
        }
    }
}

/// True for a type that mentions a reference or a non-`'static` lifetime.
#[derive(Default)]
struct Borrows(bool);

impl<'ast> Visit<'ast> for Borrows {
    fn visit_type_reference(&mut self, _: &'ast TypeReference) {
        self.0 = true;
    }

    fn visit_lifetime(&mut self, lifetime: &'ast Lifetime) {
        if lifetime.ident != "static" {
            self.0 = true;
        }
    }
}

#[derive(Default)]
struct HasImplTrait(bool);

impl<'ast> Visit<'ast> for HasImplTrait {
    fn visit_type_impl_trait(&mut self, _: &'ast TypeImplTrait) {
        self.0 = true;
    }
}

/// The pieces of one method the shim can take over.
struct Shimmed {
    forwarder: ImplItemFn,
    declaration: TokenStream2,
    definition: TokenStream2,
}

/// True if `tokens` contains `Self::Name` with a capitalized name: an associated type or
/// const, which would not resolve in the helper trait's impl.
fn names_associated_item(tokens: TokenStream2) -> bool {
    let tokens: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    for (at, token) in tokens.iter().enumerate() {
        match token {
            proc_macro2::TokenTree::Group(group) => {
                if names_associated_item(group.stream()) {
                    return true;
                }
            }
            proc_macro2::TokenTree::Ident(ident) if ident == "Self" => {
                let colons = matches!(
                    (tokens.get(at + 1), tokens.get(at + 2)),
                    (Some(proc_macro2::TokenTree::Punct(a)), Some(proc_macro2::TokenTree::Punct(b)))
                        if a.as_char() == ':' && b.as_char() == ':'
                );
                if let (true, Some(proc_macro2::TokenTree::Ident(name))) =
                    (colons, tokens.get(at + 3))
                    && name.to_string().starts_with(char::is_uppercase)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// True for `#[instrument]` from `tracing`, also when written `#[tracing::instrument]`.
fn is_instrument(attr: &Attribute) -> bool {
    attr.path()
        .segments
        .last()
        .is_some_and(|segment| segment.ident == "instrument")
}

/// True if `#[instrument]` arguments set the span's name: `name = ...` or a bare literal.
fn names_span(args: TokenStream2) -> bool {
    let mut starts_argument = true;
    for token in args {
        let is_name = match &token {
            proc_macro2::TokenTree::Ident(ident) => ident == "name",
            proc_macro2::TokenTree::Literal(_) => true,
            _ => false,
        };
        if starts_argument && is_name {
            return true;
        }
        starts_argument =
            matches!(&token, proc_macro2::TokenTree::Punct(punct) if punct.as_char() == ',');
    }
    false
}

/// Pins the span name of an `#[instrument]` to `method`, since the attribute moves to the
/// helper and would otherwise name the span after that.
fn name_span(attr: &Attribute, method: &syn::Ident) -> Attribute {
    let path = attr.path();
    let name = method.to_string();
    match &attr.meta {
        Meta::Path(_) => parse_quote!(#[#path(name = #name)]),
        Meta::List(list) if !names_span(list.tokens.clone()) => {
            let args = &list.tokens;
            parse_quote!(#[#path(name = #name, #args)])
        }
        _ => attr.clone(),
    }
}

fn shim(method: &ImplItemFn, ty_generics: &syn::TypeGenerics<'_>) -> Option<Shimmed> {
    let sig = &method.sig;
    if names_associated_item(quote!(#method)) {
        return None;
    }
    if sig.asyncness.is_none()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return None;
    }
    let instrumented = method.attrs.iter().any(is_instrument);
    let mut inputs = sig.inputs.iter();
    let receiver = match inputs.next()? {
        FnArg::Receiver(receiver)
            if receiver.reference.is_some() && receiver.colon_token.is_none() =>
        {
            receiver
        }
        _ => return None,
    };
    let mutability = &receiver.mutability;
    let mut fresh = FreshLifetimes::default();
    let receiver_lifetime = fresh.next();
    let mut direct_inputs = Vec::new();

    let mut names = Vec::new();
    let mut shim_inputs = Vec::new();
    let mut rebinds = Vec::new();
    for input in inputs {
        let FnArg::Typed(typed) = input else {
            return None;
        };
        if !typed.attrs.is_empty() {
            return None;
        }
        // A `_` argument still lives until the body has run; give it a name to carry it.
        let (name, binding) = match typed.pat.as_ref() {
            Pat::Ident(pattern) if pattern.by_ref.is_none() && pattern.subpat.is_none() => {
                (pattern.ident.clone(), pattern.mutability)
            }
            // `#[instrument]` records named arguments, so a made-up name would be a new field.
            Pat::Wild(_) if instrumented => return None,
            Pat::Wild(_) => (format_ident!("__arg{}", names.len()), None),
            _ => return None,
        };
        let mut probe = HasImplTrait::default();
        probe.visit_type(&typed.ty);
        if probe.0 {
            return None;
        }
        let ty = &typed.ty;
        let mut shim_ty = (**ty).clone();
        let mut namer = NameLifetimes::default();
        namer.visit_type_mut(&mut shim_ty);
        if namer.unsupported {
            return None;
        }
        names.push(name.clone());
        let mut direct_ty = (**ty).clone();
        fresh.visit_type_mut(&mut direct_ty);
        direct_inputs.push(quote!(#name: #direct_ty));
        shim_inputs.push(quote!(#name: #shim_ty));
        rebinds.push(quote!(let #binding #name = #name;));
    }

    let mut output: Type = match &sig.output {
        ReturnType::Default => parse_quote!(()),
        ReturnType::Type(_, ty) => (**ty).clone(),
    };
    let mut probe = HasImplTrait::default();
    probe.visit_type(&output);
    if probe.0 {
        return None;
    }
    let declared_output = output.clone();
    // The outer method must be async_trait's own signature expansion, or a call
    // allocates twice. That needs an output that borrows nothing, since the helper gives
    // all its references one lifetime, and no attribute that wraps an `async fn`.
    // `#[instrument]` is fine: it moves to the helper, whose `Box::pin(async move { .. })`
    // body it recognizes and instruments in place.
    let mut output_borrows = Borrows::default();
    output_borrows.visit_type(&output);
    let plain = method.attrs.iter().all(|attr| {
        is_instrument(attr)
            || ["doc", "allow", "expect", "warn", "deny", "forbid", "cfg"]
                .iter()
                .any(|name| attr.path().is_ident(name))
    });
    if output_borrows.0 || !plain {
        return None;
    }
    let mut namer = NameLifetimes::default();
    namer.visit_type_mut(&mut output);
    if namer.unsupported {
        return None;
    }

    let lifetime = Lifetime::new(LIFETIME, Span::call_site());
    let shim_name = format_ident!("__shim_{}", sig.ident);
    // Lint levels and cfgs written on the method apply to its body, which moves.
    let carried: Vec<_> = method
        .attrs
        .iter()
        .filter(|attr| {
            [
                "allow", "expect", "warn", "deny", "forbid", "cfg", "cfg_attr",
            ]
            .iter()
            .any(|name| attr.path().is_ident(name))
        })
        .collect();
    let cfgs: Vec<_> = carried
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .collect();
    let spans = method
        .attrs
        .iter()
        .filter(|attr| is_instrument(attr))
        .map(|attr| name_span(attr, &sig.ident));
    let body = &method.block;
    let future = quote! {
        ::core::pin::Pin<::std::boxed::Box<
            dyn ::core::future::Future<Output = #output> + ::core::marker::Send + #lifetime
        >>
    };

    let declaration = quote! {
        #(#cfgs)*
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        fn #shim_name<#lifetime>(&#lifetime #mutability self, #(#shim_inputs),*) -> #future;
    };
    let definition = quote! {
        #(#carried)*
        #(#spans)*
        #[allow(
            clippy::too_many_arguments,
            clippy::type_complexity,
            clippy::let_unit_value,
            clippy::let_and_return,
            clippy::diverging_sub_expression,
            clippy::no_effect_underscore_binding,
            clippy::used_underscore_binding,
            clippy::redundant_locals
        )]
        fn #shim_name<#lifetime>(&#lifetime #mutability self, #(#shim_inputs),*) -> #future {
            ::std::boxed::Box::pin(async move {
                // An `async move` block captures only what it names. Naming every argument
                // keeps unused ones (a guard, a permit) alive until the body has run, and
                // drops them in the order an `async fn` would.
                #(#rebinds)*
                // Fixes the block's output type so `return` and `?` infer as in an `async fn`.
                if let ::core::option::Option::Some(__ret) = ::core::option::Option::None::<#output> {
                    #[allow(unreachable_code)]
                    return __ret;
                }
                let __ret: #output = #body;
                #[allow(unreachable_code)]
                __ret
            })
        }
    };

    let mut forwarder = method.clone();
    forwarder.attrs.retain(|attr| !is_instrument(attr));
    // The body, where the lint fires, moved to the helper; an `expect` left here would be
    // unfulfilled.
    for attr in &mut forwarder.attrs {
        if attr.path().is_ident("expect")
            && let Meta::List(list) = &mut attr.meta
        {
            list.path = parse_quote!(allow);
        }
    }
    let ident = &sig.ident;
    let lifetimes = &fresh.names;
    forwarder.attrs.push(parse_quote!(
        #[allow(clippy::type_complexity, clippy::needless_lifetimes, clippy::extra_unused_lifetimes)]
    ));
    forwarder.sig = parse_quote!(
        fn #ident<#(#lifetimes,)* 'async_trait>(
            &#receiver_lifetime #mutability self,
            #(#direct_inputs),*
        ) -> ::core::pin::Pin<::std::boxed::Box<
            dyn ::core::future::Future<Output = #declared_output> + ::core::marker::Send + 'async_trait
        >>
        where
            #(#lifetimes: 'async_trait,)*
            Self: 'async_trait
    );
    forwarder.block = parse_quote!({
        <Self as __AsyncTraitShim #ty_generics>::#shim_name(self, #(#names),*)
    });
    Some(Shimmed {
        forwarder,
        declaration,
        definition,
    })
}

fn expand(mut item: ItemImpl) -> TokenStream2 {
    let mut declarations = Vec::new();
    let mut definitions = Vec::new();
    let generics = item.generics.clone();
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    for member in &mut item.items {
        let ImplItem::Fn(method) = member else {
            continue;
        };
        if let Some(shimmed) = shim(method, &ty_generics) {
            declarations.push(shimmed.declaration);
            definitions.push(shimmed.definition);
            *method = shimmed.forwarder;
        }
    }
    if declarations.is_empty() {
        return quote!(#[::async_trait::async_trait] #item);
    }
    let self_ty = &item.self_ty;
    let mut trait_path = item
        .trait_
        .as_ref()
        .expect("checked by the caller")
        .1
        .clone();
    if let Some(last) = trait_path.segments.last_mut() {
        last.arguments = syn::PathArguments::None;
    }
    // The const block keeps the helper trait out of the surrounding namespace.
    quote! {
        const _: () = {
            // A trait's methods are in scope inside its own impl; keep that true for the moved bodies.
            #[allow(unused_imports)]
            use #trait_path as _;
            trait __AsyncTraitShim #impl_generics #where_clause {
                #(#declarations)*
            }
            impl #impl_generics __AsyncTraitShim #ty_generics for #self_ty #where_clause {
                #(#definitions)*
            }
            #[::async_trait::async_trait]
            #item
        };
    }
}
