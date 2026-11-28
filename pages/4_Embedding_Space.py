"""Embedding Space — how close brands are, visually and in what they say.

Thin UI wrapper over ``src.embeddings``. The preloaded dataset ships with
precomputed embeddings and a matching search index (``build_index.py``);
recomputing is only needed after adding data.
"""
from __future__ import annotations

import os

import streamlit as st

import ui

from src import dataset
from src import embeddings as emb
from src import vision

ui.setup("Embedding Space", "🧭",
         "Images, video and text in one shared space, so brands can be compared "
         "visually and in what they say.")
ui.filter_note()
corpus = ui.full_corpus()


def _resolve_secret(*names: str) -> str | None:
    for name in names:
        try:
            v = st.secrets.get(name)
        except Exception:
            v = None
        v = v or os.environ.get(name)
        if v:
            return v
    return None


@st.cache_resource(show_spinner="Loading text encoder …")
def _text_encoder(name: str):
    return emb.get_text_encoder(name)


@st.cache_resource(show_spinner="Loading CLIP encoder …")
def _clip_encoder(name: str):
    return emb.get_clip_encoder(name)


@st.cache_resource(show_spinner="Loading Whisper model …")
def _whisper(name: str):
    return emb.get_whisper_model(name)


@st.cache_data(show_spinner="Projecting to 2-D …", max_entries=16)
def _project(key, method: str, n_neighbors: int, min_dist: float, _vecs):
    return emb.reduce_2d(_vecs, method=method, n_neighbors=n_neighbors, min_dist=min_dist)


# --------------------------------------------------------------------------- #
# 1. embeddings (precomputed for the preloaded data; recompute after uploads)
# --------------------------------------------------------------------------- #
result = st.session_state.get("embeddings")

with st.expander("Advanced: recompute embeddings", expanded=result is None):
    if result is None:
        st.info("The data has changed since the embeddings were built (e.g. files were "
                "added). Recompute to use this page, Drift Detection and Ask the Data.")
    c1, c2 = st.columns(2)
    text_model = c1.text_input("Text model", emb.TEXT_MODEL)
    clip_model = c2.text_input("Image + text model (CLIP)", emb.CLIP_MODEL)
    c3, c4 = st.columns(2)
    image_root = c3.text_input("Local image folder (optional)",
                               help="Files named <id>.jpg/png … or matching the media file name.")
    video_root = c4.text_input("Local video folder (optional)")
    c5, c6, c7 = st.columns(3)
    n_keyframes = c5.slider("Keyframes per video", 1, 12, 4)
    transcribe = c6.checkbox("Transcribe video (Whisper)", False,
                             help="Heavy; needs openai-whisper + ffmpeg.")
    whisper_size = c7.selectbox("Whisper size", ["tiny", "base", "small"], index=1,
                                disabled=not transcribe)
    c8, c9 = st.columns(2)
    download_remote = c8.checkbox("Download remote media links", False,
                                  help="Fetch image/video URLs that aren't stored locally. "
                                       "Instagram CDN links expire within days.")
    max_downloads = c9.number_input("Max new downloads", 0, 5000, 40,
                                    disabled=not download_remote)
    apify_token = _resolve_secret("APIFY_TOKEN")

    if st.button("Compute embeddings", type="primary" if result is None else "secondary"):
        bar = st.progress(0.0, text="Starting …")

        def _cb(done: int, total: int, msg: str) -> None:
            bar.progress(min(done / max(total, 1), 1.0), text=msg)

        try:
            result = emb.embed_corpus(
                corpus, text_encoder=_text_encoder(text_model),
                clip_encoder=_clip_encoder(clip_model),
                whisper_model=_whisper(whisper_size) if transcribe else None,
                n_keyframes=n_keyframes, image_root=image_root or None,
                video_root=video_root or None, transcribe=transcribe,
                download_remote=download_remote, apify_token=apify_token,
                max_downloads=int(max_downloads) if download_remote else None,
                text_model=text_model, clip_model=clip_model, progress=_cb)
        except ImportError as exc:
            bar.empty()
            st.error(str(exc))
            st.stop()
        bar.progress(1.0, text="Building search index …")
        # the preloaded data owns .chroma; anything else gets its own index
        fp = st.session_state.corpus_fp
        persist_dir = ui.INDEX_DIR if emb.index_fingerprint(ui.INDEX_DIR) in (None, fp) \
            else ".chroma_session"
        try:
            emb.persist_to_chroma(result, persist_dir, reset=True, fingerprint=fp)
        except ImportError as exc:
            st.warning(f"Search index not built: {exc}")
        bar.empty()
        for key in ("post_dynamics", "retrieval_split"):
            st.session_state.pop(key, None)
        st.session_state.embeddings = result
        st.session_state.embedding_config = {
            "text_model": text_model, "clip_model": clip_model, "n_keyframes": n_keyframes,
            "transcribe": transcribe, "whisper_size": whisper_size if transcribe else None,
            "image_root": image_root or None, "video_root": video_root or None,
            "persist_dir": persist_dir, "download_remote": download_remote,
            "precomputed": False}
        st.success(f"Embedded {int(result.ok.sum()):,} of {len(result.df):,} records and "
                   "rebuilt the search index.")

if result is None:
    st.stop()

# --------------------------------------------------------------------------- #
# 2. coverage
# --------------------------------------------------------------------------- #
src_counts = result.df.loc[result.ok, "emb_source"].value_counts()
visual = int(src_counts[[s for s in src_counts.index if s.startswith("clip-image")
                         or s.startswith("clip-video")]].sum())
m1, m2, m3 = st.columns(3)
m1.metric("Records embedded", f"{int(result.ok.sum()):,}")
m2.metric("Embedded from real images/video", f"{visual:,}")
m3.metric("Model", result.clip_model)
with st.expander("How each record was embedded"):
    st.dataframe(src_counts.rename("records").to_frame(), width="stretch")
    st.dataframe(result.df[["id", "entity", "source", "modality", "emb_source", "emb_note"]],
                 width="stretch", hide_index=True)

with st.expander("Advanced: image descriptions & composition features"):
    st.caption("Describe image/video content, score how well each caption matches the "
               "image, or compute pixel features (brightness, contrast, …). All become "
               "engagement predictors. The preloaded data already has image descriptions.")
    vc1, vc2 = st.columns(2)
    with vc1:
        do_caption = st.checkbox("Describe images/video + score caption match", False)
        vprovider = st.radio("Provider", ["gemini", "ollama", "blip", "precomputed (CSV)"],
                             horizontal=True, disabled=not do_caption)
        gkey, vmodel = None, vision.rag.DEFAULT_MODEL
        ollama_model, ollama_host = vision.DEFAULT_OLLAMA_MODEL, vision.DEFAULT_OLLAMA_HOST
        blip_model, caption_csv = vision.DEFAULT_BLIP_MODEL, None
        key_col, caption_col, max_items = "media_url", "vision_caption", 20
        if vprovider == "precomputed (CSV)":
            k1, k2 = st.columns(2)
            key_col = k1.text_input("Key column", "media_url", disabled=not do_caption)
            caption_col = k2.text_input("Description column", "vision_caption",
                                        disabled=not do_caption)
            caption_csv = st.file_uploader("Descriptions CSV", type=["csv"],
                                           disabled=not do_caption)
        else:
            max_items = st.number_input("Max calls this run", 0, 2000,
                                        20 if vprovider == "gemini" else 200,
                                        disabled=not do_caption)
            if vprovider == "gemini":
                vmodel = st.text_input("Gemini model", vision.rag.DEFAULT_MODEL,
                                       disabled=not do_caption)
                gkey = _resolve_secret("GEMINI_API_KEY", "GOOGLE_API_KEY")
                if do_caption and not gkey:
                    gkey = st.text_input("Gemini API key", type="password")
            elif vprovider == "ollama":
                ollama_model = st.text_input("Ollama model", vision.DEFAULT_OLLAMA_MODEL,
                                             disabled=not do_caption)
                ollama_host = st.text_input("Ollama host", vision.DEFAULT_OLLAMA_HOST,
                                            disabled=not do_caption)
            else:
                blip_model = st.text_input("BLIP model", vision.DEFAULT_BLIP_MODEL,
                                           disabled=not do_caption)
    with vc2:
        do_composition = st.checkbox("Compute pixel composition features", False)

    if st.button("Run", disabled=not (do_caption or do_composition)):
        corpus_now = ui.full_corpus()
        if do_caption and vprovider == "precomputed (CSV)":
            if caption_csv is None:
                st.error("Upload a descriptions CSV first.")
            else:
                try:
                    caps = vision.load_precomputed_captions_csv(
                        caption_csv, key_col=key_col, caption_col=caption_col)
                    enriched = vision.apply_precomputed_captions(
                        corpus_now, caps, key_col=key_col, caption_col=caption_col,
                        encoder=_text_encoder(text_model))
                    ui.set_corpus(dataset.add_search_text(enriched))
                    st.success("Descriptions applied. Recompute embeddings to use them in search.")
                except KeyError as exc:
                    st.error(str(exc))
        elif do_caption:
            try:
                with st.spinner(f"Describing media with {vprovider} …"):
                    enriched = vision.enrich_corpus_captions(
                        corpus_now, provider=vprovider, api_key=gkey or None, model=vmodel,
                        ollama_model=ollama_model, ollama_host=ollama_host,
                        blip_model=blip_model, image_root=image_root or None,
                        video_root=video_root or None, download_remote=download_remote,
                        apify_token=apify_token, max_items=int(max_items),
                        text_encoder=_text_encoder(text_model))
                ui.set_corpus(dataset.add_search_text(enriched))
                st.success("Descriptions added. Recompute embeddings to use them in search.")
            except (ImportError, RuntimeError) as exc:
                st.error(str(exc))
        if do_composition:
            try:
                with st.spinner("Computing pixel composition features …"):
                    comp = vision.corpus_composition_features(
                        corpus_now, image_root=image_root or None,
                        video_root=video_root or None, download_remote=download_remote,
                        apify_token=apify_token)
                st.session_state.composition_features = comp
                st.success(f"Composition features computed for "
                           f"{int(comp['img_brightness'].notna().sum())}/{len(comp)} records.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"{type(exc).__name__}: {exc}")

# --------------------------------------------------------------------------- #
# 3. which records to compare
# --------------------------------------------------------------------------- #
st.divider()
BASIS = {"Brand posts": ("instagram_post",), "Audience": None, "Everything": None}
basis = st.segmented_control(
    "Based on", list(BASIS), default="Brand posts",
    help="Brand posts = each brand's own Instagram posts: its visual and verbal identity. "
         "Audience = comments, Reddit and reviews about it. Everything = all records.") \
    or "Brand posts"
sel = ui.mask(result.df) & result.df["emb_ok"]
if basis == "Brand posts":
    sel &= result.df["source"].eq("instagram_post")
elif basis == "Audience":
    sel &= result.df["voice"].eq("Audience")
sel = sel.to_numpy()
if sel.sum() < 3:
    st.info("Fewer than 3 records match — widen the filters.")
    st.stop()
vecs = result.clip[sel]
df_sel = result.df[sel].reset_index(drop=True)
view_key = (st.session_state.corpus_fp, repr(ui.active_filters()), basis, result.clip_model)

# --------------------------------------------------------------------------- #
# 4. 2-D map
# --------------------------------------------------------------------------- #
st.subheader("Map")
p1, p2, p3, p4 = st.columns(4)
method = p1.selectbox("Method", ["umap", "pca"])
color_by = p2.selectbox("Colour by", ["entity", "source", "modality", "voice"],
                        format_func=lambda c: "brand" if c == "entity" else c)
n_neighbors = p3.slider("Neighbours (UMAP)", 2, 50, 15, disabled=method != "umap")
min_dist = p4.slider("Spread (UMAP)", 0.0, 0.99, 0.1, disabled=method != "umap")
coords, used = _project(view_key, method, n_neighbors, min_dist, vecs)
if used != method:
    st.caption(f"{emb.UMAP_HINT} — showing {used.upper()}.")
st.plotly_chart(emb.plot_embedding_scatter(coords, df_sel, color_col=color_by,
                                           centroid_col="entity", title=""),
                width="stretch")
st.session_state.setdefault("embedding_config", {}).update(
    projection=method, color_by=color_by, n_neighbors=n_neighbors, min_dist=min_dist,
    basis=basis)

# --------------------------------------------------------------------------- #
# 5. brand similarity + gap analysis
# --------------------------------------------------------------------------- #
small = ui.small_groups(df_sel, "entity")
keep = ~df_sel["entity"].astype(str).isin(small).to_numpy()
if small:
    st.caption(f"Left out of the comparisons below (fewer than {ui.MIN_GROUP_ROWS} "
               f"records): {', '.join(small)}")
centroids = emb.compute_centroids(vecs[keep], df_sel.loc[keep, "entity"])

st.subheader("How similar the brands are")
if len(centroids) < 2:
    st.info("Need at least two brands to compare.")
else:
    cos_df = emb.cosine_matrix(centroids)
    hcol, tcol = st.columns([3, 2])
    hcol.plotly_chart(emb.plot_centroid_heatmap(cos_df, title=""), width="stretch")
    tcol.dataframe(cos_df.round(3), width="stretch")

    st.subheader("Gap analysis")
    roles = df_sel.groupby("entity")["entity_role"].agg(lambda s: s.mode().iat[0]).to_dict()
    brands = list(centroids.index)
    st.caption("How far each brand's average content sits from the others. Lower = more alike.")
    focal = [b for b in brands if roles.get(b) == "focal_brand"] or brands[:1]
    anchor = st.selectbox("Compare", brands, index=brands.index(focal[0]))
    others = [b for b in brands if b != anchor]
    pairs = [(anchor, b) for b in others]
    gap_df = emb.gap_analysis(centroids, pairs, relative=True)
    closest, furthest = gap_df.sort_values("cosine_distance").iloc[[0, -1]]["side_b"]
    st.caption(f"All brands here sit close together — they share a category — so distances "
               f"are compared with each other. {anchor} is closest to **{closest}** and "
               f"most distinct from **{furthest}**.")
    st.plotly_chart(emb.plot_gap_bars(gap_df, title=""), width="stretch")
    for _, row in gap_df.sort_values("cosine_distance").iterrows():
        st.markdown(f"**{row['side_a']} ↔ {row['side_b']}** · distance "
                    f"`{row['cosine_distance']:.3f}` · _{row['band']}_  \n"
                    f"{row['interpretation']}")
    st.session_state.embedding_config["gap_pairs"] = [list(p) for p in pairs]

# --------------------------------------------------------------------------- #
# 6. post dynamics
# --------------------------------------------------------------------------- #
st.subheader("Post consistency")
st.caption("For each post: how close it is to the brand's own recent posts, how "
           "repetitive it is versus the previous post, and whether it moved toward or "
           "away from the brand's usual look after a strong or weak post.")
window_days = st.slider("Look-back window (days)", 7, 365, 90)
if st.button("Compute post consistency"):
    with st.spinner("Computing …"):
        dyn = emb.post_dynamics_features(result, window_days=window_days)
    st.session_state.post_dynamics = dyn
    st.session_state.embedding_config["post_dynamics_window_days"] = window_days

dyn = st.session_state.get("post_dynamics")
if dyn is not None and len(dyn):
    show = dyn.merge(result.df[["id", "entity", "date"]], on="id", how="left", suffixes=("", "_r"))
    show = show[show["id"].isin(df_sel["id"])]
    show = show.sort_values("date", ascending=False).head(15).copy()
    show["readout"] = show.apply(emb.convergence_readout, axis=1)
    st.dataframe(show[["entity", "date", "brand_identity_alignment",
                       "post_to_post_similarity", "readout"]].round(3)
                 .rename(columns={"entity": "brand"}),
                 width="stretch", hide_index=True)
