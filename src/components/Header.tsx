import { NavLink, Link } from 'react-router-dom';
import { Menu, Moon, Sun, Waypoints } from 'lucide-react';
import { useTheme } from '../lib/theme';
import { tracks } from '../content';

export function Header({ onMenu, showMenu }: { onMenu?: () => void; showMenu?: boolean }) {
  const { theme, toggle } = useTheme();
  return (
    <header className="app-header">
      {showMenu && (
        <button className="btn btn-ghost btn-icon menu-btn" onClick={onMenu} aria-label="Open chapters">
          <Menu />
        </button>
      )}
      <Link to="/" className="brand">
        <span className="brand-logo">λ</span>
        <span>Learn</span>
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
