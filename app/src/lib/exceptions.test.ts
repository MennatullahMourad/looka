import { describe, expect, it } from 'vitest'
import { normalizeApps } from './exceptions.ts'

describe('installed apps from the plugin', () => {
  it('accepts a plain array or { apps }, drops broken rows, sorts by name', () => {
    const a = [{ label: 'Zoom', package: 'z' }, { label: 'Classroom', package: 'c' }]
    expect(normalizeApps(a).map((x) => x.label)).toEqual(['Classroom', 'Zoom'])
    expect(normalizeApps({ apps: a })).toHaveLength(2)
    expect(normalizeApps([{ label: 'x' } as never, ...a])).toHaveLength(2)
    expect(normalizeApps(null)).toEqual([])
  })
})
