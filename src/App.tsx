import { useEffect, useState, type CSSProperties } from 'react';
import { HashRouter, Outlet, Route, Routes, useLocation, useParams, Navigate } from 'react-router-dom';
import { AnimatePresence, motion } from 'motion/react';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';
import { Home } from './pages/Home';
import { Roadmap } from './pages/Roadmap';
import { TrackPage } from './pages/TrackPage';
import { ChapterQuizPage, LessonPage } from './pages/LessonPage';
import { getTrack } from './content';
import { ThemeProvider } from './lib/theme';
import { useSidebar } from './lib/useSidebar';

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [pathname]);
  return null;
}

function TrackLayout() {
  const { trackId } = useParams();
  const track = getTrack(trackId);
  const [drawer, setDrawer] = useState(false);
  const { pathname } = useLocation();
  const sidebar = useSidebar();
  useEffect(() => setDrawer(false), [pathname]);
  if (!track) return <Navigate to="/" replace />;
  return (
    <>
      <Header showMenu onMenu={() => setDrawer(true)} sidebar={{ collapsed: sidebar.collapsed, toggle: sidebar.toggle }} />
      <div
        className={`layout track-${track.id}${sidebar.collapsed ? ' sidebar-collapsed' : ''}${sidebar.resizing ? ' resizing' : ''}`}
        style={{ '--sidebar-w': `${sidebar.width}px` } as CSSProperties}
      >
        <aside className="sidebar" id="sidebar" inert={sidebar.collapsed}>
          <Sidebar track={track} />
        </aside>
        {!sidebar.collapsed && <div className="sidebar-resizer" {...sidebar.handleProps} />}
        <main className="main">
          <Outlet />
        </main>
      </div>
      <AnimatePresence>
        {drawer && (
          <>
            <motion.div className="drawer-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setDrawer(false)} />
            <motion.aside
              className="drawer"
              initial={{ x: '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: '-100%' }}
              transition={{ type: 'spring', damping: 32, stiffness: 320 }}
            >
              <Sidebar track={track} onNavigate={() => setDrawer(false)} />
            </motion.aside>
          </>
        )}
      </AnimatePresence>
    </>
  );
}

function PlainLayout() {
  return (
    <>
      <Header />
      <main>
        <Outlet />
      </main>
    </>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <HashRouter>
        <ScrollToTop />
        <Routes>
          <Route element={<PlainLayout />}>
            <Route path="/" element={<Home />} />
            <Route path="/roadmap" element={<Roadmap />} />
          </Route>
          <Route path="/:trackId" element={<TrackLayout />}>
            <Route index element={<TrackPage />} />
            <Route path=":chapterId/quiz" element={<ChapterQuizPage />} />
            <Route path=":chapterId/:lessonId" element={<LessonPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </HashRouter>
    </ThemeProvider>
  );
}
