import { describe, expect, it } from 'vitest';
import {
  SIDEBAR_DEFAULT,
  SIDEBAR_MAX,
  SIDEBAR_MIN,
  clampSidebarWidth,
  maxSidebarWidth,
  parseSidebarCollapsed,
  parseSidebarWidth,
} from '../src/lib/useSidebar';

describe('sidebar width', () => {
  it('clamps to [min, max]', () => {
    expect(clampSidebarWidth(50)).toBe(SIDEBAR_MIN);
    expect(clampSidebarWidth(5000)).toBe(SIDEBAR_MAX);
    expect(clampSidebarWidth(321.6)).toBe(322);
    expect(clampSidebarWidth(450, 400)).toBe(400);
    expect(clampSidebarWidth(NaN)).toBe(SIDEBAR_DEFAULT);
    expect(clampSidebarWidth(Infinity)).toBe(SIDEBAR_DEFAULT);
  });

  it('caps max at half the viewport but never below min', () => {
    expect(maxSidebarWidth(1920)).toBe(SIDEBAR_MAX);
    expect(maxSidebarWidth(1000)).toBe(500);
    expect(maxSidebarWidth(300)).toBe(SIDEBAR_MIN);
  });

  it('parses stored widths defensively', () => {
    expect(parseSidebarWidth(null)).toBe(SIDEBAR_DEFAULT);
    expect(parseSidebarWidth('')).toBe(SIDEBAR_DEFAULT);
    expect(parseSidebarWidth('abc')).toBe(SIDEBAR_DEFAULT);
    expect(parseSidebarWidth('-40')).toBe(SIDEBAR_DEFAULT);
    expect(parseSidebarWidth('12px')).toBe(SIDEBAR_DEFAULT);
    expect(parseSidebarWidth('360')).toBe(360);
    expect(parseSidebarWidth('10')).toBe(SIDEBAR_MIN);
    expect(parseSidebarWidth('99999')).toBe(SIDEBAR_MAX);
  });

  it('parses the collapsed flag', () => {
    expect(parseSidebarCollapsed('1')).toBe(true);
    expect(parseSidebarCollapsed('true')).toBe(true);
    expect(parseSidebarCollapsed('0')).toBe(false);
    expect(parseSidebarCollapsed(null)).toBe(false);
    expect(parseSidebarCollapsed('garbage')).toBe(false);
  });
});
