// @ts-check
import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';
import sitemap from '@astrojs/sitemap';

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
