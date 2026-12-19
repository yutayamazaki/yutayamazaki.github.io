import { getCollection } from 'astro:content';
import type { APIRoute } from 'astro';

const escapeXml = (value: string) => value
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');

export const GET: APIRoute = async ({ site }) => {
  if (!site) throw new Error('Astro site URL is required for the sitemap.');

  const posts = await getCollection('blog');
  const pages = ['/', '/about/'].map((path) =>
    `  <url><loc>${escapeXml(new URL(path, site).href)}</loc></url>`,
  );
  const articles = posts.map(({ id, data }) => {
    const path = id.split('/').map(encodeURIComponent).join('/');
    const url = new URL(`/blog/${path}/`, site).href;
    const lastmod = data.updatedDate.toISOString().slice(0, 10);
    return `  <url><loc>${escapeXml(url)}</loc><lastmod>${lastmod}</lastmod></url>`;
  });

  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
    `${[...pages, ...articles].join('\n')}\n</urlset>\n`;

  return new Response(xml, { headers: { 'Content-Type': 'application/xml; charset=utf-8' } });
};
