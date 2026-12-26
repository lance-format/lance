// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::collections::HashMap;

use futures::stream::{StreamExt, TryStreamExt};
use lance_core::{Error, Result};
use lance_io::storage::PathPart;

use super::{
    TagContents, Tags, base_tags_path, read_listed_ref, select_ref_page, tag_name_from_selector,
    tag_path,
};

impl Tags<'_> {
    pub async fn fetch_tags(&self) -> Result<Vec<(String, TagContents)>> {
        Ok(self.fetch_page(None, None).await?.0)
    }

    /// Read metadata for at most `limit` tags after an exclusive name boundary.
    /// An absent limit reads all remaining entries. Pass the returned token
    /// unchanged to continue. Each page lists the current names anew.
    ///
    /// ```
    /// # async fn example(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let (page, next) = refs.tags().fetch_page(None, Some(10)).await?;
    /// assert!(page.len() <= 10);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn fetch_page(
        &self,
        start_after: Option<&str>,
        limit: Option<usize>,
    ) -> Result<(Vec<(String, TagContents)>, Option<String>)> {
        self.fetch_page_inner(start_after, limit, None).await
    }

    /// List the record whose key in [`Self::list`] equals `name` exactly.
    ///
    /// This includes historical aliases. The directory is always listed.
    /// An unmatched string returns an empty map even if it is not a valid
    /// reference name. Only the matching record's contents are read.
    ///
    /// ```
    /// # async fn example(refs: &lance_table_runtime::refs::Refs) -> lance_core::Result<()> {
    /// let tags = refs.tags().list_by_name("release").await?;
    /// assert!(tags.keys().all(|key| key == "release"));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn list_by_name(&self, name: &str) -> Result<HashMap<String, TagContents>> {
        let (tags, _) = self.fetch_page_inner(None, None, Some(name)).await?;
        Ok(tags.into_iter().collect())
    }

    async fn fetch_page_inner(
        &self,
        start_after: Option<&str>,
        limit: Option<usize>,
        exact_name: Option<&str>,
    ) -> Result<(Vec<(String, TagContents)>, Option<String>)> {
        if limit == Some(0) {
            return Ok((Vec::new(), None));
        }
        let root_location = self.refs.root()?;
        let base_path = base_tags_path(&root_location.path);
        let files = self.storage().list_with_delimiter(Some(&base_path)).await?;
        let mut records = Vec::with_capacity(files.objects.len());
        let mut name_counts: HashMap<String, usize> = HashMap::new();
        for file in files.objects {
            let Some(stem) = file
                .location
                .filename()
                .and_then(|name| name.strip_suffix(".json"))
            else {
                continue;
            };
            let name = tag_name_from_selector(stem)?.into_owned();
            *name_counts.entry(name.clone()).or_default() += 1;
            records.push((stem.to_owned(), name, file.location));
        }

        // Historical S3 adapters could write the same tag at different locations.
        // Keep every version visible to cleanup. Only the object addressed by get/update/delete
        // may claim the logical name when there is a collision.
        let tags = records.into_iter().map(|(stem, name, location)| {
            let key = if name_counts[&name] == 1 || location == tag_path(&root_location.path, &name)
            {
                name
            } else if stem == name {
                // The raw spelling needs an alias. Its once-escaped spelling is available
                // because the canonical object uses the logical name above.
                PathPart::from(stem.as_str()).as_ref().to_owned()
            } else {
                stem
            };
            (key, location)
        });

        let mut tags = tags
            .filter(|(key, _)| exact_name.is_none_or(|wanted| key.as_str() == wanted))
            .collect();
        let next = select_ref_page(&mut tags, start_after, limit, |name| {
            tag_path(&root_location.path, name)
        });
        let page = futures::stream::iter(tags)
            .map(|(name, path)| async move {
                // A concurrent delete can remove a tag between LIST and GET.
                let contents =
                    read_listed_ref(|| TagContents::from_path(&path, self.storage())).await?;
                Ok::<_, Error>(contents.map(|contents| (name, contents)))
            })
            .buffer_unordered(10)
            .try_filter_map(futures::future::ok)
            .try_collect::<Vec<_>>()
            .await?;
        Ok((page, next))
    }

    /// List tag names and the contents of their stored records.
    ///
    /// If historical records decode to the same name, the record addressed by
    /// [`Self::get`] takes that name. Other records use percent-escaped read
    /// selectors so all tagged versions remain addressable and visible to cleanup.
    pub async fn list(&self) -> Result<HashMap<String, TagContents>> {
        self.fetch_tags()
            .await
            .map(|tags| tags.into_iter().collect())
    }

    pub async fn list_tags_ordered(
        &self,
        order: Option<Ordering>,
    ) -> Result<Vec<(String, TagContents)>> {
        let mut tags = self.fetch_tags().await?;
        tags.sort_by(|a, b| {
            let desired_ordering = order.unwrap_or(Ordering::Greater);
            let version_ordering = a.1.version.cmp(&b.1.version);
            let version_result = match desired_ordering {
                Ordering::Less => version_ordering,
                _ => version_ordering.reverse(),
            };
            version_result.then_with(|| a.0.cmp(&b.0))
        });
        Ok(tags)
    }
}
