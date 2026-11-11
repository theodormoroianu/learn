import { tracks } from '../src/content';

/** Every page of the app, derived from the curriculum registry. */
export const routes: string[] = [
  '/',
  '/roadmap',
  ...tracks.flatMap((t) => [
    `/${t.id}`,
    ...t.chapters.flatMap((c) => [...c.lessons.map((l) => `/${t.id}/${c.id}/${l.id}`), `/${t.id}/${c.id}/quiz`]),
  ]),
];
