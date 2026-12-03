import { useState } from "react";
import { AlertTriangle, Boxes, CheckCircle2, Layers, Package, RefreshCw, Search } from "lucide-react";
import { api } from "../api";
import type { Ctx } from "../components/Dashboard";
import { ProductBars, SplitBar } from "../components/charts";
import { Card, PageHead, Segmented, Tile } from "../components/ui";
import { fmtAgo, fmtInt } from "../format";

export default function Products({ data, notify }: Ctx) {
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<"all" | "counted" | "missing">("all");
  const { health, totals, products } = data;
  const cat = health.catalog;
  const counted = products.filter((p) => p.count > 0);
  const categories = new Map<string, number>();
  for (const p of products) categories.set(p.category || "Uncategorised", (categories.get(p.category || "Uncategorised") ?? 0) + p.count);
  const needle = q.trim().toLowerCase();
  const rows = products
    .filter((p) => filter === "all" || (filter === "counted" ? p.count > 0 : !p.recognisable))
    .filter((p) => !needle || [p.code, p.name, p.category, p.sku].some((s) => s?.toLowerCase().includes(needle)))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));

  return (
    <>
      <PageHead title="Product analytics" sub={`Catalog version ${cat.version || "—"} · synced ${fmtAgo(cat.syncedAt)}`}
        right={<button className="btn" onClick={() => api.syncCatalog().then(() => notify("Catalog sync requested")).catch(() => {})}>
          <RefreshCw size={14} className={cat.syncing ? "spin" : ""} />Sync catalog</button>} />

      {cat.lastError && <div className="banner banner-warn"><AlertTriangle size={16} /><span className="grow">Last catalog sync failed: {cat.lastError}</span></div>}

      <div className="kpis kpis-4">
        <Tile icon={<Boxes size={14} />} label="Products" value={fmtInt(cat.products)} sub={`${categories.size} categories`} />
        <Tile icon={<CheckCircle2 size={14} />} label="Recognisable" value={`${fmtInt(cat.recognisable)}/${fmtInt(cat.products)}`}
          sub={`${fmtInt(cat.products - cat.recognisable)} have no reference media`} />
        <Tile icon={<Layers size={14} />} label="Recognition vectors" value={fmtInt(cat.galleryVectors)} sub="reference embeddings on device" />
        <Tile icon={<Package size={14} />} label="Products counted" value={fmtInt(counted.length)} sub={`${fmtInt(totals.accepted)} items recognised`} />
      </div>

      <div className="grid-main">
        <Card title="Counts by product" sub="Recognised items since service start, top 10">
          <ProductBars products={products} />
        </Card>
        <Card title="Recognition outcome" sub="All jobs since service start">
          <SplitBar accepted={totals.accepted} rejected={totals.rejected} />
          <div className="mini-head" style={{ marginTop: 18 }}>By category</div>
          {[...categories.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([c, n]) => (
            <div className="mini-row" key={c}><span>{c}</span><b>{fmtInt(n)}</b></div>
          ))}
        </Card>
      </div>

      <Card title="Product catalog" sub={`${fmtInt(rows.length)} of ${fmtInt(products.length)} products`}
        right={
          <div className="filters">
            <Segmented label="Product filter" value={filter} onChange={setFilter}
              options={[{ value: "all", label: "All" }, { value: "counted", label: "Counted" }, { value: "missing", label: "No media" }]} />
            <label className="search"><Search size={14} />
              <input placeholder="Code, name, SKU…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search products" />
            </label>
          </div>
        }>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Code</th><th>Name</th><th>Category</th><th>SKU</th><th>Recognisable</th><th className="num">Counted</th><th className="num">Share</th></tr></thead>
            <tbody>
              {rows.length === 0 && <tr><td colSpan={7}><span className="muted">{products.length ? "No products match" : "Catalog not synced yet"}</span></td></tr>}
              {rows.map((p) => (
                <tr key={p.id}>
                  <td><b>{p.code}</b></td>
                  <td>{p.name}</td>
                  <td><span className="muted">{p.category || "—"}</span></td>
                  <td><span className="muted">{p.sku || "—"}</span></td>
                  <td>{p.recognisable
                    ? <span className="pill pill-good"><CheckCircle2 size={12} />Yes</span>
                    : <span className="pill pill-warn"><AlertTriangle size={12} />No media</span>}</td>
                  <td className="num">{fmtInt(p.count)}</td>
                  <td className="num">{totals.accepted ? `${((p.count / totals.accepted) * 100).toFixed(1)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
