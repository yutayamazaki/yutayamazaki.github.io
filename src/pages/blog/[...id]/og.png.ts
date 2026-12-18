import { fileURLToPath } from 'node:url';
import type { APIRoute, InferGetStaticPropsType } from 'astro';
import { publicDir, srcDir } from 'astro:config/server';
import { getCollection } from 'astro:content';
import sharp from 'sharp';
import { shareImageSize, siteName } from '../../../site';

export async function getStaticPaths() {
  const posts = await getCollection('blog');
  return posts.map(({ id, data }) => ({ params: { id }, props: { title: data.title } }));
}

// Noto Sans JP Bold, from the Noto CJK Sans 2.004 release (OFL-1.1).
const fontfile = fileURLToPath(new URL('assets/og/NotoSansJP-Bold.otf', srcDir));
const logoFile = fileURLToPath(new URL('favicon.svg', publicDir));
const { width, height } = shareImageSize;
const margin = 88;
const contentWidth = width - 2 * margin;
const logoSize = 52;
const logoGap = 18;
const headerTop = 64;
const dividerTop = 152;
const titleTop = 188;
const titleHeight = height - titleTop - 80;

// sRGB equivalents of the layout's stone-50, stone-200 and stone-900.
const background = '#fafaf9';
const divider = '#e7e5e4';
const ink = '#1c1917';

const wordSegmenter = new Intl.Segmenter('ja', { granularity: 'word' });
const katakanaRuns = /([\p{Script=Katakana}ー]+)/u;

function escapeText(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

function keepWordTogether(value: string) {
  return `<span allow_breaks="false">${escapeText(value)}</span>`;
}

function titleMarkup(title: string) {
  // Keep contiguous katakana together even if the dictionary finds several words in it.
  return title.split(katakanaRuns).map((part, index) => {
    if (index % 2 === 1) return keepWordTogether(part);
    return Array.from(wordSegmenter.segment(part), ({ segment, isWordLike }) => (
      isWordLike ? keepWordTogether(segment) : escapeText(segment)
    )).join('');
  }).join('');
}

function renderText(markup: string, size: number, maxWidth?: number, maxHeight?: number) {
  return sharp({
    text: {
      text: `<span lang="ja" foreground="${ink}">${markup}</span>`,
      font: `Noto Sans JP Bold ${size}`,
      fontfile,
      width: maxWidth,
      height: maxHeight,
      align: 'centre',
      wrap: 'word-char',
      rgba: true,
    },
  }).png().toBuffer({ resolveWithObject: true });
}

async function renderTitle(title: string) {
  const markup = titleMarkup(title);
  const [large, twoLines] = await Promise.all([
    renderText(markup, 74, contentWidth),
    renderText('国Ag\n国Ag', 74, contentWidth),
  ]);
  // Measure two lines in the current environment because font metrics vary by platform.
  if (large.info.width <= contentWidth && large.info.height <= twoLines.info.height + 16) return large;

  const compact = await renderText(markup, 60, contentWidth);
  if (compact.info.width <= contentWidth && compact.info.height <= titleHeight) return compact;

  // Allow a break inside a word if it is too long to fit on a line.
  return renderText(escapeText(title), 60, contentWidth, titleHeight);
}

export const GET: APIRoute<InferGetStaticPropsType<typeof getStaticPaths>> = async ({ props }) => {
  const title = props.title.trim() || siteName;
  const [logo, name, headline] = await Promise.all([
    sharp(logoFile).resize(logoSize, logoSize).png().toBuffer(),
    renderText(escapeText(siteName), 30),
    renderTitle(title),
  ]);
  const headlineLeft = Math.round((width - headline.info.width) / 2);

  const png = await sharp({ create: { width, height, channels: 3, background } })
    .composite([
      { input: logo, left: margin, top: headerTop },
      {
        input: name.data,
        left: margin + logoSize + logoGap,
        top: headerTop + Math.round((logoSize - name.info.height) / 2),
      },
      {
        input: { create: { width: contentWidth, height: 2, channels: 3, background: divider } },
        left: margin,
        top: dividerTop,
      },
      {
        input: headline.data,
        left: headlineLeft,
        top: titleTop + Math.round((titleHeight - headline.info.height) / 2),
      },
    ])
    .png()
    .toBuffer();

  return new Response(new Uint8Array(png), { headers: { 'Content-Type': 'image/png' } });
};
