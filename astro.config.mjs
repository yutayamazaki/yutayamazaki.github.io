// @ts-check
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';
import sitemap from '@astrojs/sitemap';

process.env.FONTCONFIG_FILE ??= fileURLToPath(new URL('./src/assets/og/fonts.conf', import.meta.url));

const site = 'https://yutayamazaki.github.io';

export default defineConfig({
  site,
  output: 'static',
  integrations: [sitemap({
    filter: (page) => !new URL(page).pathname.startsWith('/blog/'),
    customSitemaps: [new URL('/blog-sitemap.xml', site).href],
  })],
  vite: { plugins: [tailwindcss()] },
});
