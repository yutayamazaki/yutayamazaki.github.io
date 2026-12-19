# 個人ブログ

Astro、TypeScript、Tailwind CSS で作成した静的ブログです。

## 開発

Node.js 26.15.1 以上と npm を使用します。

```sh
npm ci
npm run dev
```

- `npm run check`: Astro と TypeScript の検査
- `npm run build`: 静的ファイルを `dist/` に生成
- `npm run preview`: Astro でビルド結果をプレビュー

## 記事を書く

`src/content/blog/` に Markdown ファイルを追加します。ファイルのパスが `/blog/` 以下の URL になります。

```md
---
title: "記事のタイトル"
description: "記事の説明"
pubDate: 2026-12-11
updatedDate: 2026-12-11
---

本文を書きます。
```

`pubDate` と `updatedDate` はどちらも必須です。新規記事では同じ日付を設定し、記事の内容を大きく更新したときに `updatedDate` を変更します。`updatedDate` は `pubDate` 以降の日付にしてください。

記事の公開日はページと構造化データに出力され、更新日はサイトマップの `lastmod` に反映されます。記事以外のページを追加した場合は `src/pages/sitemap.xml.ts` にも追加してください。

記事のタイトルから、SNS で共有したときに表示される OGP 画像をビルド時に生成します。

サイト名と説明は `src/layouts/Layout.astro` と `src/pages/index.astro` で変更できます。

## GitHub Pages へのデプロイ

GitHub の `yutayamazaki` アカウントに `yutayamazaki.github.io` という公開リポジトリを作成します。リポジトリの **Settings → Pages → Source** で **GitHub Actions** を選択すると、`main` への push で [ブログ](https://yutayamazaki.github.io/) が更新されます。

初回の push の後で Pages を有効にした場合は、**Actions → Deploy to GitHub Pages → Run workflow** で公開できます。

## 依存関係のセキュリティ対応

`package.json` の `overrides` で、SVG 最適化に使う `svgo` とその `css-select` が利用する `css-what` を修正版に固定しています。上流の依存関係が対応したら、この一時的な設定の削除を検討してください。
