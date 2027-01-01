import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'

// Vitest globals are off, so Testing Library cannot register its own auto-cleanup.
// Without it, mounted trees keep scheduling work (rAF loops, React scheduler
// tasks) after jsdom is torn down, which surfaces as unhandled errors.
afterEach(cleanup)
