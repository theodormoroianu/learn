import { NavLink, Link } from 'react-router-dom';
import { Menu, Moon, PanelLeftClose, PanelLeftOpen, Sun, Waypoints } from 'lucide-react';
import { useTheme } from '../lib/theme';
import { tracks } from '../content';
import { BrandMark } from './BrandMark';

const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

export function Header({
  onMenu,
  showMenu,
  sidebar,
}: {
  onMenu?: () => void;
  showMenu?: boolean;
  /** Desktop sidebar collapse control (track pages only). */
  sidebar?: { collapsed: boolean; toggle: () => void };
}) {
  const { theme, toggle } = useTheme();
  const sidebarLabel = `${sidebar?.collapsed ? 'Show' : 'Hide'} sidebar (${isMac ? '⌘' : 'Ctrl+'}B)`;
  return (
    <header className="app-header">
      {showMenu && (
        <button className="btn btn-ghost btn-icon menu-btn" onClick={onMenu} aria-label="Open chapters">
          <Menu />
        </button>
      )}
      {sidebar && (
        <button
          className="btn btn-ghost btn-icon sidebar-toggle"
          onClick={sidebar.toggle}
          aria-label={sidebar.collapsed ? 'Show sidebar' : 'Hide sidebar'}
          aria-expanded={!sidebar.collapsed}
          aria-controls="sidebar"
          aria-keyshortcuts="Control+B Meta+B"
          title={sidebarLabel}
        >
          {sidebar.collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
        </button>
      )}
      <Link to="/" className="brand" aria-label="Underhood — home">
        <BrandMark />
        <span>Underhood</span>
      </Link>
      <nav className="header-nav">
        {tracks.map((t) => (
          <NavLink key={t.id} to={`/${t.id}`} className={({ isActive }) => (isActive ? 'active' : '')}>
            {t.title}
          </NavLink>
        ))}
        <NavLink to="/roadmap" className={({ isActive }) => (isActive ? 'active' : '')}>
          Roadmap
        </NavLink>
      </nav>
      <span className="header-spacer" />
      <Link to="/roadmap" className="btn btn-ghost btn-icon roadmap-btn" aria-label="Roadmap">
        <Waypoints />
      </Link>
      <button className="btn btn-ghost btn-icon theme-toggle" onClick={toggle} aria-label="Toggle theme">
        {theme === 'dark' ? <Sun /> : <Moon />}
      </button>
    </header>
  );
}
