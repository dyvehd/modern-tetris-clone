export type ChangelogRelease = {
  /** UTC timestamp of the production rollout. */
  at: string
  changes: string[]
}

// Newest first. Timestamps are when each release went live in production;
// the browser formats them in the player's local date and time.
export const changelog: ChangelogRelease[] = [
  {
    at: '2026-12-18T20:25:00Z',
    changes: [
      'Added this Changelog and its unseen-update indicator.',
      'The Changelog remembers when you last checked it and shows a green dot when a newer release is live.',
    ],
  },
  {
    at: '2026-12-18T20:03:26Z',
    changes: ['Added the emmental cheese favicon to browser tabs.'],
  },
  {
    at: '2026-12-18T19:55:55Z',
    changes: [
      'Added Survival mode with timed rising cheese, a survival clock, dig stats, and configurable cheese intervals.',
      'Added clock-preserving Survival undo and enabled Retry mistakes for manual Survival moves.',
      'Added Retry on... to choose which move ratings trigger automatic retry, from Brilliant through Blunder.',
      'Matched the Cheese interval and Retry on controls to the card typography.',
    ],
  },
  {
    at: '2026-12-18T13:57:13Z',
    changes: [
      'Accelerated Flint search with SIMD evaluation, parallel trial workers, incremental row evaluation, and bounded caches.',
      'Sped up move grading and ordered parallel beam expansion in the browser trainer.',
      'Made Max autoplay event-driven for smoother high-speed play.',
    ],
  },
]
