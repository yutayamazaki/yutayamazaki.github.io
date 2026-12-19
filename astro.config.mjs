// @ts-check
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';

process.env.FONTCONFIG_FILE ??= fileURLToPath(new URL('./src/assets/og/fonts.conf', import.meta.url));

const site = 'https://yutayamazaki.github.io';

export default defineConfig({
  site,
  output: 'static',
  vite: { plugins: [tailwindcss()] },
});
