import SectionPage from '../components/SectionPage'
import sketch from '../data/jepa-sketch.json'
import map from '../generated/map-jepa.json'
import { sections } from '../lib/sections'

export default function Jepa() {
  return <SectionPage section={sections.jepa} sketch={sketch.svg} map={map.html} />
}
