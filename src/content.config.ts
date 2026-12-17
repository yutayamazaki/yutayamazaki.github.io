import { defineCollection } from 'astro:content';
import { z } from 'astro/zod';
import { glob } from 'astro/loaders';

const blog = defineCollection({
  loader: glob({ base: './src/content/blog', pattern: '**/*.md' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    pubDate: z.coerce.date(),
    updatedDate: z.coerce.date(),
  }).refine(({ pubDate, updatedDate }) => updatedDate >= pubDate, {
    path: ['updatedDate'],
    message: 'updatedDate must be on or after pubDate',
  }),
});

export const collections = { blog };
