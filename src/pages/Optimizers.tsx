import SectionPage from '../components/SectionPage'
import sketch from '../data/optimizers-sketch.json'
import map from '../generated/map-optimizers.json'
import { sections } from '../lib/sections'

export default function Optimizers() {
  return <SectionPage section={sections.optimizers} sketch={sketch.svg} map={map.html} />
}
