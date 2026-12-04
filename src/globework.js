// The globe's mesh, built off the page's thread (a module Worker of map.html): a fine level takes seconds, and the
// tables for each further anchor level (a stop of the Morphing setting) nearly as long. Requests are answered one at
// a time, in the order they came.
//   { level, anchorLevel, mesh: true } -> { g, nb, bk }: geodesic(level, anchorLevel), with g.anchorLevel, its cells'
//                                         neighbours, and its cells by place (cellBuckets)
//   { level, anchorLevel }             -> { anchorOf, anchorTri }: that anchor level's tables alone
// Every typed array is transferred, not copied.
import { geodesic, neighbours, cellBuckets } from './globe.js?v=20261201a';

onmessage = ({ data: { level, anchorLevel, mesh } }) => {
  const g = geodesic(level, anchorLevel);
  const out = mesh
    ? { g: { ...g, anchorLevel }, nb: neighbours(g), bk: cellBuckets(g.centres) }
    : { anchorOf: g.anchorOf, anchorTri: g.anchorTri };
  postMessage(
    out,
    [...Object.values(mesh ? out.g : out), ...(mesh ? [out.nb, ...Object.values(out.bk)] : [])]
      .filter(ArrayBuffer.isView)
      .map((a) => a.buffer),
  );
};
