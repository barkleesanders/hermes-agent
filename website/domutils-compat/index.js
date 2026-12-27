// domutils 3.x has unfixed denial-of-service advisories; the fixes exist only in 4.x.
// cheerio 1.2.0 (via cheerio-select 2 and css-select 5) calls `DomUtils.isTag`, which
// 4.x no longer re-exports, so re-export the domhandler predicates alongside it.
export * from 'domutils-v4';
export { hasChildren, isCDATA, isComment, isDocument, isTag, isText } from 'domhandler';
