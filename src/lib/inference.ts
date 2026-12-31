import data from '../data/inference.json'
import { seriesOf } from './content'

/** The Inference section. To add an article: publish it with this `series` name, then put its slug in src/data/inference.json. */
export const inference = data
export const inferenceParts = seriesOf(data.series)
export const isInference = (series?: string) => series === data.series
