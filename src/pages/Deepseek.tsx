import SectionPage from '../components/SectionPage'
import sketch from '../data/deepseek-sketch.json'
import { sections } from '../lib/sections'

export default function Deepseek() {
  return <SectionPage section={sections.deepseek} sketch={sketch.svg} />
}
