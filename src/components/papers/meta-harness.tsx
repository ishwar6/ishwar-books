import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/meta-harness')

/** The 3D scenes of the Meta-Harness pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_mh_tool: paperScene({
    load: async () => (await from()).createToolLoop, title: "One rule in the harness", ask: "Parser", lines: 4,
    modes: [["strict", "Strict"], ["loose", "Loose"]],
    label: "A pile of text grows: question, thought, action. With the strict parser the model itself adds a made-up result, the calculator is never called, and the answer is wrong. With the loose parser the action goes to the calculator and the real result comes back into the pile.",
    note: "The first question of our run, with the 1.5B model. The pile is the prompt.",
  }),
  pp_mh_trace: paperScene({
    load: async () => (await from()).createTrace, title: "Where did it go wrong?", ask: "Feedback", lines: 4,
    modes: [["score", "A score"], ["trace", "Full traces"]],
    label: "Eighty cases as beads on a rising spiral. With a score only, the beads are grey and the last one turns pink: something is wrong. With the traces a line leads from case 80 back to case 12, where a wrong label was stored.",
    note: "The story of cases 12 and 80 is the example above, and the sizes are from our own run with 60 cases.",
  }),
  pp_mh_search: paperScene({
    load: async () => (await from()).createSearch, title: "Once around the loop", ask: "Step", lines: 4,
    modes: [["read", "Read"], ["write", "Write"], ["test", "Test"], ["store", "Store"]],
    label: "A pile of folders, a round proposer and a box for the frozen model. The proposer opens three folders, writes two new files, the files go through the model, and then they join the pile as two new folders.",
    note: "The pile with six folders is an example. Two new harnesses in each round is the setting of the text-classification run.",
  }),
  pp_mh_draft: paperScene({
    load: async () => (await from()).createDraft, title: "Search twice", ask: "Call", lines: 4,
    modes: [["draft", "1. Draft"], ["check", "2. Check"]],
    label: "A map of solved cases, with the patient in the middle above it. The first search picks the five nearest cases. The second picks five cases with the drafted disease and five with other diseases, and lifts them up for the comparison.",
    note: "A made-up map: near dots are similar texts. Amber is reflux, and blue is every other disease.",
  }),
  pp_mh_hill: paperScene({
    load: async () => (await from()).createHill, title: "The hill of BM25", ask: "Document", lines: 4,
    modes: [["d1", "Document 1"], ["d2", "2"], ["d4", "4"]],
    label: "A curved surface. It rises fast with the first hit of a word and then gets flat, and it is lower for long documents. Three balls mark documents 1, 2 and 4 of the example.",
    note: "k1 = 1.5, b = 0.75 and a mean length of 7.6 tokens, as above. The height is the term part, before the rarity of the word.",
  }),
  pp_mh_luck: paperScene({
    load: async () => (await from()).createLuck, title: "The lucky winner", ask: "Equal candidates", lines: 4,
    modes: [["1", "1"], ["4", "4"], ["10", "10"], ["40", "40"]],
    label: "A group of towers, the search scores of candidates that are all equally good. An orange sheet marks their true level, 40 percent. With more candidates the highest tower stands further above the sheet, and it is marked as the winner.",
    note: "The towers stand where sorted scores lie on average. The last line of the table is the exact result above.",
  }),
  pp_mh_exam: paperScene({
    load: async () => (await from()).createExam, title: "Practice and exam", ask: "Messages", lines: 4,
    modes: [["search", "Search set"], ["test", "Test set"]],
    label: "Thirteen towers, one for each candidate, sorted by score. On the search set candidate 012 stands at the end as the best with 58 percent. On the test set the towers change places: 012 falls to 50 percent and 006 is at the top with 55.",
    note: "The 13 candidates of Run 1. The colours follow two of them.",
  }),
}
