import { StrictMode, lazy, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import 'katex/dist/katex.min.css'
import './styles/base.css'
import './styles/prose.css'
import './styles/layout.css'
import './styles/paper.css'
import './styles/competitions.css'
import Layout from './components/Layout'
import Home from './pages/Home'
import Writings from './pages/Writings'
import Attention from './pages/Attention'
import Inference from './pages/Inference'
import Deepseek from './pages/Deepseek'
import History from './pages/History'
import Optimizers from './pages/Optimizers'
import Jepa from './pages/Jepa'
import Post from './pages/Post'
import Competitions from './pages/Competitions'
import Competition from './pages/Competition'
import CompetitionEntry from './pages/CompetitionEntry'
import Books from './pages/Books'
import Book from './pages/Book'
import Chapter from './pages/Chapter'
import TopicMap from './pages/Map'
import About from './pages/About'
import Videos from './pages/Videos'
import Video from './pages/Video'
import Papers from './pages/Papers'
import Paper from './pages/Paper'
import PaperPart from './pages/PaperPart'
import NotFound from './pages/NotFound'
import Demos from './pages/Demos'

const PaperRead = lazy(() => import('./pages/PaperRead'))   // pdf.js is large: load it only on this page
const PaperDemo = lazy(() => import('./pages/PaperDemo'))   // each demo loads its models on its own page

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Home />} />
          <Route path="inference" element={<Inference />} />
          <Route path="attention" element={<Attention />} />
          <Route path="deepseek" element={<Deepseek />} />
          <Route path="history" element={<History />} />
          <Route path="optimizers" element={<Optimizers />} />
          <Route path="jepa" element={<Jepa />} />
          <Route path="writings" element={<Writings />} />
          <Route path="writings/:slug" element={<Post />} />
          <Route path="competitions" element={<Competitions />} />
          <Route path="competitions/:slug" element={<Competition />} />
          <Route path="competitions/:slug/:entry" element={<CompetitionEntry />} />
          <Route path="books" element={<Books />} />
          <Route path="books/:book" element={<Book />} />
          <Route path="books/:book/:chapter" element={<Chapter />} />
          <Route path="papers" element={<Papers />} />
          <Route path="demos" element={<Demos />} />
          <Route path="papers/:paper" element={<Paper />} />
          <Route path="papers/:paper/read" element={<Suspense fallback={null}><PaperRead /></Suspense>} />
          <Route path="papers/:paper/demo" element={<Suspense fallback={null}><PaperDemo /></Suspense>} />
          <Route path="papers/:paper/:part" element={<PaperPart />} />
          <Route path="videos" element={<Videos />} />
          <Route path="videos/:slug" element={<Video />} />
          <Route path="map" element={<TopicMap />} />
          <Route path="about" element={<About />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)
