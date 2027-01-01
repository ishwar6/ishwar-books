import SectionPage from '../components/SectionPage'
import sketch from '../data/attention-sketch.json'
import map from '../data/attention-map.json'
import { sections } from '../lib/sections'

export default function Attention() {
  return <SectionPage section={sections.attention} sketch={sketch.svg} map={map.html} />
}
