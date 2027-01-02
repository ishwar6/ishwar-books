import attention from '../data/attention.json'
import deepseek from '../data/deepseek.json'
import history from '../data/history.json'
import inference from '../data/inference.json'
import optimizers from '../data/optimizers.json'
import jepa from '../data/jepa.json'
import { seriesOf } from './content'

interface Stage { title: string; text: string; parts: { slug: string; line: string }[]; pages?: { to: string; title: string; line: string }[]; more: { to: string; text: string }[] }
export interface Section { path: string; name: string; title: string; series: string; lead: string; jump?: { to: string; text: string }; stages: Stage[] }

/** Subjects with a page of their own. To add an article: publish it with this `series` name, then put its slug in the data file. */
export const sections: Record<'inference' | 'attention' | 'deepseek' | 'jepa' | 'history' | 'optimizers', Section> = {
  inference: { path: '/inference', name: 'Inference', ...inference },
  attention: { path: '/attention', name: 'Attention', ...attention },
  deepseek: { path: '/deepseek', name: 'DeepSeek', ...deepseek },
  jepa: { path: '/jepa', name: 'JEPA', ...jepa },
  optimizers: { path: '/optimizers', name: 'Optimizers', ...optimizers },
  history: { path: '/history', name: 'History', ...history },
}
/** The address of a stage on its section page. */
export const stageId = (title: string) => title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
export const sectionOf = (series?: string) => Object.values(sections).find((s) => s.series === series)
export const partsOf = (section: Section) => seriesOf(section.series)
