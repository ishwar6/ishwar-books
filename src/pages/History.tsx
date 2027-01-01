import SectionPage from '../components/SectionPage'
import sketch from '../data/history-sketch.json'
import map from '../generated/map-history.json'
import { sections } from '../lib/sections'

export default function History() {
  return <SectionPage section={sections.history} sketch={sketch.svg} map={map.html} />
}
