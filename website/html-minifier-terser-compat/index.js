// html-minifier-terser has no fixed release for its advisories. Its maintained
// successor, html-minifier, is ESM only, while both consumers here load the
// minifier with require() and await (or return into a promise) minify().
async function minify(html, options = {}) {
  const {
    removeScriptTypeAttributes,
    removeStyleLinkTypeAttributes,
    sortClassName,
    ...rest
  } = options;
  // html-minifier merged these two into one option and renamed the third.
  if (removeScriptTypeAttributes || removeStyleLinkTypeAttributes) {
    rest.removeDefaultTypeAttributes = true;
  }
  if (sortClassName !== undefined) rest.sortClassNames = sortClassName;
  const htmlMinifier = await import('html-minifier');
  return htmlMinifier.minify(html, rest);
}

module.exports = { minify };
