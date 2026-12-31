import SectionPage from '../components/SectionPage'
import sketch from '../data/inference-sketch.json'
import { sections } from '../lib/sections'

export default function Inference() {
  return <SectionPage section={sections.inference} sketch={sketch.svg} />
}
