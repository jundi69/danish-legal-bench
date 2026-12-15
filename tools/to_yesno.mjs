// Rewrite the 30 appeal-board and Ombudsman items of items/pilot_v0.jsonl as yes/no questions on fixed templates.
// Why: a no-context check answered the four-option versions far above chance (Ombudsman 12/12, appeals 13/18),
// because the correct option was the most specific one. Keeps the old options in options_4way_v0 / answer_4way_v0.
// Idempotent: re-running rewrites question/options/answer from the table below and each item's outcome_class.
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const F = `${ROOT}items/pilot_v0.jsonl`;
export const APPEAL = (x) => `Blev ${x} helt eller delvist ændret, ophævet eller hjemvist til fornyet behandling?`;
export const FOB = (x) => `Fandt ombudsmanden grundlag for at kritisere ${x} eller for at henstille, at sagen blev genoptaget?`;
const Q = {
  'retsinfo_2026_10340-1': APPEAL('afgørelsen om overvåget samvær mellem det ufødte barn og A'),
  'retsinfo_2026_9326-1': APPEAL('afgørelsen om at anbringe det ufødte barn B'),
  'retsinfo_2026_9326-2': APPEAL('afgørelsen om at anbringe det ufødte barn B1'),
  'retsinfo_2026_10064-1': APPEAL('afgørelsen om at anbringe B2 og B1'),
  'retsinfo_2026_9671-1': APPEAL('afgørelsen om genbehandlingsfristen for anbringelsen af A'),
  'retsinfo_2026_10230-1': APPEAL('afgørelsen om ophør af den særlige støtte'),
  'retsinfo_2026_10229-1': APPEAL('afgørelsen om beregningen af barselsdagpengene'),
  'retsinfo_2026_10228-1': APPEAL('afgørelsen om beregningen af sygedagpengene'),
  'retsinfo_2026_9964-1': APPEAL('afslaget på hjemmetræning'),
  'retsinfo_2026_9670-1': APPEAL('afslaget på udskiftning af elscooteren'),
  'retsinfo_2026_9481-1': APPEAL('afslaget på anerkendelse af sygdommen som erhvervssygdom'),
  'retsinfo_2025_10226-1': APPEAL('afslaget på en kontant tilskudsordning'),
  'retsinfo_2026_9042-1': APPEAL('påbuddet til museet'),
  'retsinfo_2026_9649-1': APPEAL('Udlændingestyrelsens afslag fra april 2025'),
  'retsinfo_2026_9648-1': APPEAL('Udlændingestyrelsens afslag'),
  'retsinfo_2025_10354-1': APPEAL('afslaget på tidsubegrænset opholdstilladelse'),
  'retsinfo_2026_9646-1': APPEAL('Udlændingestyrelsens afslag'),
  'retsinfo_2026_9366-1': APPEAL('påbuddet til restauranten'),
  'fob_2025_9065-1': FOB('Civilstyrelsens beslutning om hverken at bekræfte eller afkræfte, om styrelsen havde dokumenter omfattet af anmodningen,'),
  'fob_2026_10-1': FOB('Justitsministeriets undtagelse af oplysningerne i kommentarboksene og mailkorrespondancen efter offentlighedslovens § 33, nr. 5,'),
  'fob_2025_10-1': FOB('Kulturministeriets behandling af anmodningen om aktindsigt i talepapiret, som den stod efter afgørelsen af 3. juni 2025,'),
  'fob_2025_9069-1': FOB('Transportministeriets delvise afslag på aktindsigt i oplysningerne om brændstofforbrug og -omkostninger'),
  'fob_2026_9-1': FOB('Skatteankestyrelsens afvisning af selskabets klage'),
  'fob_2026_9068-1': FOB('Udenrigsministeriets undtagelse af oplysninger efter offentlighedslovens § 30, nr. 1, og § 32, stk. 1,'),
  'fob_2026_4-1': FOB('Københavns Kommunes håndtering af sagen om lærerens udtalelser til avisen'),
  'fob_2025_14-1': FOB('politiets berostillelse af våbensagerne'),
  'fob_2026_5-1': FOB('myndighedernes afslag på aktindsigt i eventuelle disciplinære reaktioner over for vicepolitiinspektøren'),
  // Not on the template: the ombudsman found the admission unlawful but neither used a criticism word nor
  // recommended reopening, so "kritisere ... eller henstille" had no clear answer (flagged by the key re-check).
  'fob_2025_9-1': 'Fandt ombudsmanden, at X Skole under de foreliggende omstændigheder kunne optage datteren efter farens ansøgning?',
  'fob_2025_15-1': FOB('Forsvarsministeriets undtagelse af oplysninger efter offentlighedslovens § 31'),
  'fob_2025_7-1': FOB('myndighedernes vurdering af, at notatet ikke indeholdt ekstraheringspligtige oplysninger,'),
};
const YES = new Set(['medhold', 'delvis medhold', 'hjemvist', 'ændret', 'kritik', 'delvis kritik', 'henstilling']);
const ANSWER_OVERRIDE = { 'fob_2025_9-1': 'B' }; // the school could not admit the daughter

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replaceAll('\\', '/').split('/').pop())) {
  const out = fs.readFileSync(F, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).map((i) => {
    if (!Q[i.id]) return i;
    const v0 = i.options_4way_v0 ? { options_4way_v0: i.options_4way_v0, answer_4way_v0: i.answer_4way_v0 } : { options_4way_v0: i.options, answer_4way_v0: i.answer };
    return { ...i, ...v0, question: Q[i.id], options: { A: 'Ja', B: 'Nej' }, answer: ANSWER_OVERRIDE[i.id] || (YES.has(i.outcome_class) ? 'A' : 'B'),
      format_note: 'converted from four-option v0 after the no-context check' };
  });
  fs.writeFileSync(F, out.map((o) => JSON.stringify(o)).join('\n') + '\n');
  const c = {}; for (const o of out) c[o.answer] = (c[o.answer] || 0) + 1;
  console.log(`${out.length} items, answers ${JSON.stringify(c)}`);
}
