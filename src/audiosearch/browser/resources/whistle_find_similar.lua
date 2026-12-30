-- Whistle smart Find Similar ReaScript Action (protocol spot1).
-- Automatically chooses between:
--   1) Direct source slice (zero-render, <10ms) for a single dry audio item;
--   2) Post-FX master bounce (auto-closing render dialog) to %LOCALAPPDATA%/AudioSearchTool/reaper-spot/queries/
--      for multi-item layers, MIDI, active Take/Track/Folder FX, stretch markers,
--      active Pitch/Playrate take envelopes, negative start offset, reversed audio,
--      large pitch/rate shifts, or bare Time Selection.

local PROTOCOL = "spot1"
local MAX_SIMILAR_SEC = 15.0
local MAX_KEEP_QUERIES = 20
local r = reaper

local function norm_sep(p)
  return (p or ""):gsub("\\", "/"):gsub("/+$", "")
end

local function join(a, b)
  return a .. "/" .. b
end

local function encode(v)
  v = tostring(v)
  return (v:gsub("[%%\r\n]", function(c) return string.format("%%%02X", c:byte()) end))
end

local function decode(v)
  return (v:gsub("%%(%x%x)", function(h) return string.char(tonumber(h, 16)) end))
end

local function read_kv(path)
  local f = io.open(path, "rb")
  if not f then return nil end
  local text = f:read("a")
  f:close()
  if not text then return nil end
  local t = {}
  for line in text:gmatch("[^\n]+") do
    local k, v = line:match("^([^=]+)=(.*)$")
    if k then t[k] = decode(v) end
  end
  return t
end

local function fmt(v)
  if type(v) == "number" then return string.format("%.17g", v) end
  if type(v) == "boolean" then return v and "1" or "0" end
  return tostring(v)
end

local function write_kv(path, list)
  local tmp = path .. ".tmp"
  local f, err = io.open(tmp, "wb")
  if not f then return false, "open: " .. tostring(err) end
  local ok = true
  for i = 1, #list, 2 do
    if not f:write(list[i], "=", encode(fmt(list[i + 1])), "\n") then
      ok = false
      break
    end
  end
  if ok and not f:write("end=1\n") then ok = false end
  local closed = f:close()
  if not ok or not closed then
    os.remove(tmp)
    return false, "write/close failed"
  end
  if r.file_exists(path) then os.remove(path) end
  local renamed, rerr = os.rename(tmp, path)
  if not renamed then
    os.remove(tmp)
    return false, "rename: " .. tostring(rerr)
  end
  return true
end

local function tip(msg)
  local mx, my = 0, 0
  if r.GetMousePosition then
    mx, my = r.GetMousePosition()
  end
  if r.TrackCtl_SetToolTip then
    r.TrackCtl_SetToolTip(msg, (mx or 0) + 16, (my or 0) + 16, true)
  end
end

local function fmt_clock(sec)
  sec = math.max(0.0, tonumber(sec) or 0.0)
  local mins = math.floor(sec / 60.0)
  local rem = sec - mins * 60.0
  if rem < 10.0 then
    return string.format("%d:0%.2f", mins, rem)
  end
  return string.format("%d:%.2f", mins, rem)
end

-- Safe single-argument tonumber wrapper: REAPER APIs often return multiple values
-- (e.g. GetMediaSourceLength returns length, lengthIsQN); passing them directly to
-- tonumber() would forward the 2nd return value as the radix base argument!
local function to_num(v, default)
  return tonumber(v) or default
end

local function has_active_take_envelope(take, env_name)
  if not r.GetTakeEnvelopeByName then return false end
  local env = r.GetTakeEnvelopeByName(take, env_name)
  if not env then return false end
  if r.CountEnvelopePoints and (r.CountEnvelopePoints(env) or 0) == 0 then
    return false
  end
  if r.GetEnvelopeStateChunk then
    local ok, chunk = r.GetEnvelopeStateChunk(env, "", false)
    if ok and type(chunk) == "string" then
      if chunk:match("^ACT 0[%s\r\n]")
        or chunk:match("\nACT 0[%s\r\n]")
        or chunk == "ACT 0"
        or chunk:match("\nACT 0$")
      then
        return false
      end
    end
  end
  return true
end

local function has_active_take_fx(take)
  if not r.TakeFX_GetCount then return false end
  local n = r.TakeFX_GetCount(take) or 0
  for i = 0, n - 1 do
    local enabled = (not r.TakeFX_GetEnabled) or r.TakeFX_GetEnabled(take, i)
    local offline = r.TakeFX_GetOffline and r.TakeFX_GetOffline(take, i) or false
    if enabled and not offline then
      return true
    end
  end
  return false
end

local function has_active_track_fx_chain(start_track)
  local tr = start_track
  while tr do
    local fx_en = r.GetMediaTrackInfo_Value(tr, "I_FXEN") or 1
    if fx_en ~= 0 and r.TrackFX_GetCount then
      local n = r.TrackFX_GetCount(tr) or 0
      for i = 0, n - 1 do
        local enabled = (not r.TrackFX_GetEnabled) or r.TrackFX_GetEnabled(tr, i)
        local offline = r.TrackFX_GetOffline and r.TrackFX_GetOffline(tr, i) or false
        if enabled and not offline then
          return true
        end
      end
    end
    tr = r.GetParentTrack and r.GetParentTrack(tr) or nil
  end
  return false
end

local function collect_selected_items(proj)
  local unmuted = {}
  local all_sel = {}
  local count = r.CountSelectedMediaItems(proj) or 0
  for i = 0, count - 1 do
    local it = r.GetSelectedMediaItem(proj, i)
    if it then
      all_sel[#all_sel + 1] = it
      if (r.GetMediaItemInfo_Value(it, "B_MUTE") or 0) == 0 then
        unmuted[#unmuted + 1] = it
      end
    end
  end
  if #unmuted > 0 then
    return unmuted
  end
  return all_sel
end

local function inspect_direct_slice(item, has_ts, ts_s, ts_e)
  local take = r.GetActiveTake(item)
  if not take then
    return nil, "empty_take"
  end
  if r.TakeIsMIDI(take) then
    return nil, "midi"
  end

  local src = r.GetMediaItemTake_Source(take)
  if not src then
    return nil, "no_source"
  end

  local is_sec = false
  local sec_ofs = 0.0
  local sec_len = 0.0
  local sec_rev = false
  local root_src = src
  if r.PCM_Source_GetSectionInfo then
    local ok_sec, o, l, rev = r.PCM_Source_GetSectionInfo(src)
    if ok_sec then
      is_sec = true
      sec_ofs = tonumber(o) or 0.0
      sec_len = tonumber(l) or 0.0
      sec_rev = (rev == true)
    end
  end
  if sec_rev then
    return nil, "reversed"
  end
  if is_sec and r.GetMediaSourceParent then
    local parent = r.GetMediaSourceParent(src)
    if parent then
      root_src = parent
    end
  end

  local file_path = r.GetMediaSourceFileName(root_src) or ""
  if file_path == "" or not r.file_exists(file_path) then
    return nil, "missing_file"
  end
  if file_path:lower():sub(-4) == ".rpp" then
    return nil, "subproject"
  end

  local raw_len, len_is_qn = r.GetMediaSourceLength(root_src)
  if len_is_qn then
    return nil, "qn_source"
  end
  local root_len = to_num(raw_len, 0.0)
  if root_len <= 0.0 then
    return nil, "zero_length"
  end

  local playrate = to_num(r.GetMediaItemTakeInfo_Value(take, "D_PLAYRATE"), 1.0)
  if playrate < 0.90 or playrate > 1.10 then
    return nil, "rate_shift"
  end

  local pitch = to_num(r.GetMediaItemTakeInfo_Value(take, "D_PITCH"), 0.0)
  local ppitch = r.GetMediaItemTakeInfo_Value(take, "B_PPITCH") or 1
  local eff_pitch = pitch + ((ppitch == 1) and 0.0 or (12.0 * math.log(playrate) / math.log(2.0)))
  if math.abs(eff_pitch) > 0.5 then
    return nil, "pitch_shift"
  end

  if r.GetTakeNumStretchMarkers and (r.GetTakeNumStretchMarkers(take) or 0) > 0 then
    return nil, "stretch_markers"
  end
  if has_active_take_envelope(take, "Pitch") or has_active_take_envelope(take, "Playrate") then
    return nil, "take_envelope"
  end

  if has_active_take_fx(take) then
    return nil, "take_fx"
  end
  local item_tr = r.GetMediaItem_Track(item)
  if has_active_track_fx_chain(item_tr) then
    return nil, "track_fx"
  end

  local item_pos = to_num(r.GetMediaItemInfo_Value(item, "D_POSITION"), 0.0)
  local item_len = to_num(r.GetMediaItemInfo_Value(item, "D_LENGTH"), 0.0)
  local item_end = item_pos + item_len
  local ov_s = item_pos
  local ov_e = item_end
  if has_ts then
    local is_s = math.max(ts_s, item_pos)
    local is_e = math.min(ts_e, item_end)
    if (is_e - is_s) >= 0.03 then
      ov_s = is_s
      ov_e = is_e
    end
  end

  local start_offs = to_num(r.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS"), 0.0)
  if start_offs < -1e-4 then
    return nil, "negative_startoffs"
  end
  local rel_s = math.max(0.0, ov_s - item_pos) * playrate
  local rel_e = math.max(rel_s + 0.02, (ov_e - item_pos) * playrate)
  local loop_src = (r.GetMediaItemInfo_Value(item, "B_LOOPSRC") or 0) == 1

  local src_s, src_e
  if is_sec then
    local cycle = (sec_len and sec_len > 0.0) and sec_len or math.max(0.01, root_len - sec_ofs)
    local local_s = (start_offs + rel_s) % cycle
    local span = math.min(rel_e - rel_s, cycle - local_s)
    src_s = sec_ofs + local_s
    src_e = src_s + span
  elseif loop_src and (start_offs + rel_s) >= root_len then
    local local_s = (start_offs + rel_s) % root_len
    src_s = local_s
    src_e = math.min(root_len, local_s + (rel_e - rel_s))
  else
    src_s = start_offs + rel_s
    src_e = math.min(root_len, start_offs + rel_e)
  end

  src_s = math.max(0.0, math.min(src_s, math.max(0.0, root_len - 0.02)))
  src_e = math.min(root_len, math.min(src_s + MAX_SIMILAR_SEC, math.max(src_s + 0.02, src_e)))

  local _, take_name = r.GetSetMediaItemTakeInfo_String(take, "P_NAME", "", false)
  local base_name = (take_name and take_name ~= "") and take_name or (file_path:match("([^/\\]+)$") or "REAPER Item")
  local label = string.format("%s [%s-%s] · REAPER 切片", base_name, fmt_clock(src_s), fmt_clock(src_e))

  return {
    path = file_path,
    start_sec = src_s,
    end_sec = src_e,
    label = label,
    mode = "slice",
  }, nil
end

local function prune_old_queries(queries_dir)
  local names = {}
  r.EnumerateFiles(queries_dir, -1)
  local i = 0
  while true do
    local name = r.EnumerateFiles(queries_dir, i)
    if not name then break end
    if name:match("^reaper_sim_.*%.wav$") then
      names[#names + 1] = name
    end
    i = i + 1
  end
  if #names <= MAX_KEEP_QUERIES then
    return
  end
  table.sort(names)
  local remove_n = #names - MAX_KEEP_QUERIES
  for idx = 1, remove_n do
    os.remove(join(queries_dir, names[idx]))
  end
end

local function render_post_fx_bounce(proj, sel_items, has_ts, ts_s, ts_e, queries_dir)
  local eff_s, eff_e
  if #sel_items > 0 then
    local min_pos, max_end
    for i = 1, #sel_items do
      local it = sel_items[i]
      local pos = to_num(r.GetMediaItemInfo_Value(it, "D_POSITION"), 0.0)
      local len = to_num(r.GetMediaItemInfo_Value(it, "D_LENGTH"), 0.0)
      local iend = pos + len
      if min_pos == nil or pos < min_pos then min_pos = pos end
      if max_end == nil or iend > max_end then max_end = iend end
    end
    eff_s = min_pos or 0.0
    eff_e = max_end or eff_s
    if has_ts then
      local is_s = math.max(ts_s, eff_s)
      local is_e = math.min(ts_e, eff_e)
      if (is_e - is_s) >= 0.03 then
        eff_s = is_s
        eff_e = is_e
      end
    end
  else
    eff_s = ts_s
    eff_e = ts_e
  end

  eff_s = math.max(0.0, eff_s)
  eff_e = math.min(eff_s + MAX_SIMILAR_SEC, eff_e)
  if (eff_e - eff_s) < 0.02 then
    return nil, "选取区间过短，无法渲染"
  end

  r.RecursiveCreateDirectory(queries_dir, 0)
  local stem = string.format("reaper_sim_%d_%06d", os.time(), math.floor((r.time_precise() * 1000000) % 1000000))
  local out_wav = join(queries_dir, stem .. ".wav")

  local prev_settings  = r.GetSetProjectInfo(proj, "RENDER_SETTINGS", 0, false)
  local prev_bounds    = r.GetSetProjectInfo(proj, "RENDER_BOUNDSFLAG", 0, false)
  local prev_spos      = r.GetSetProjectInfo(proj, "RENDER_STARTPOS", 0, false)
  local prev_epos      = r.GetSetProjectInfo(proj, "RENDER_ENDPOS", 0, false)
  local prev_sr        = r.GetSetProjectInfo(proj, "RENDER_SRATE", 0, false)
  local prev_tailflag  = r.GetSetProjectInfo(proj, "RENDER_TAILFLAG", 0, false)
  local prev_addtoproj = r.GetSetProjectInfo(proj, "RENDER_ADDTOPROJ", 0, false)
  local prev_norm      = r.GetSetProjectInfo(proj, "RENDER_NORMALIZE", 0, false)
  local prev_dither    = r.GetSetProjectInfo(proj, "RENDER_DITHER", 0, false)
  local _, prev_file   = r.GetSetProjectInfo_String(proj, "RENDER_FILE", "", false)
  local _, prev_pat    = r.GetSetProjectInfo_String(proj, "RENDER_PATTERN", "", false)
  local _, prev_fmt    = r.GetSetProjectInfo_String(proj, "RENDER_FORMAT", "", false)
  local _, prev_fmt2   = r.GetSetProjectInfo_String(proj, "RENDER_FORMAT2", "", false)

  local saved_item_mutes = {}
  local saved_track_solos = {}
  local saved_track_mutes = {}
  local saved_recmon = {}
  local master_tr = r.GetMasterTrack and r.GetMasterTrack(proj) or nil
  local saved_master_mute = nil

  r.PreventUIRefresh(1)
  local ok_run, err_run = xpcall(function()
    if master_tr then
      local orig_mm = r.GetMediaTrackInfo_Value(master_tr, "B_MUTE") or 0
      if orig_mm ~= 0 then
        saved_master_mute = orig_mm
        r.SetMediaTrackInfo_Value(master_tr, "B_MUTE", 0)
      end
    end

    local n_tracks = r.CountTracks(proj) or 0
    for ti = 0, n_tracks - 1 do
      local tr = r.GetTrack(proj, ti)
      local rec_arm = r.GetMediaTrackInfo_Value(tr, "I_RECARM") or 0
      local rec_mon = r.GetMediaTrackInfo_Value(tr, "I_RECMON") or 0
      if rec_arm > 0 and rec_mon > 0 then
        saved_recmon[#saved_recmon + 1] = { tr = tr, val = rec_mon }
        r.SetMediaTrackInfo_Value(tr, "I_RECMON", 0)
      end
    end

    if #sel_items > 0 then
      local sel_set = {}
      local target_track_seen = {}
      for i = 1, #sel_items do
        local it = sel_items[i]
        sel_set[it] = true
        local tr = r.GetMediaItem_Track(it)
        while tr do
          if not target_track_seen[tr] then
            target_track_seen[tr] = true
            local orig_m = r.GetMediaTrackInfo_Value(tr, "B_MUTE") or 0
            saved_track_mutes[#saved_track_mutes + 1] = { tr = tr, val = orig_m }
            if orig_m ~= 0 then
              r.SetMediaTrackInfo_Value(tr, "B_MUTE", 0)
            end
          end
          tr = r.GetParentTrack and r.GetParentTrack(tr) or nil
        end
      end

      local any_solo = false
      for ti = 0, n_tracks - 1 do
        local tr = r.GetTrack(proj, ti)
        local solo_v = r.GetMediaTrackInfo_Value(tr, "I_SOLO") or 0
        if solo_v > 0 then
          any_solo = true
        end
      end
      if any_solo then
        for ti = 0, n_tracks - 1 do
          local tr = r.GetTrack(proj, ti)
          local solo_v = r.GetMediaTrackInfo_Value(tr, "I_SOLO") or 0
          if solo_v > 0 then
            saved_track_solos[#saved_track_solos + 1] = { tr = tr, val = solo_v }
            r.SetMediaTrackInfo_Value(tr, "I_SOLO", 0)
          end
        end
      end

      for ti = 0, n_tracks - 1 do
        local tr = r.GetTrack(proj, ti)
        local n_items = r.CountTrackMediaItems(tr) or 0
        for ii = 0, n_items - 1 do
          local it = r.GetTrackMediaItem(tr, ii)
          local pos = to_num(r.GetMediaItemInfo_Value(it, "D_POSITION"), 0.0)
          local len = to_num(r.GetMediaItemInfo_Value(it, "D_LENGTH"), 0.0)
          if (pos + len) > (eff_s + 1e-9) and pos < (eff_e - 1e-9) then
            local orig_m = r.GetMediaItemInfo_Value(it, "B_MUTE") or 0
            local target_m = sel_set[it] and 0 or 1
            if orig_m ~= target_m then
              saved_item_mutes[#saved_item_mutes + 1] = { it = it, val = orig_m }
              r.SetMediaItemInfo_Value(it, "B_MUTE", target_m)
            end
          end
        end
      end
    end

    r.GetSetProjectInfo(proj, "RENDER_SETTINGS", 0, true)   -- Master mix
    r.GetSetProjectInfo(proj, "RENDER_BOUNDSFLAG", 0, true) -- Custom time bounds
    r.GetSetProjectInfo(proj, "RENDER_STARTPOS", eff_s, true)
    r.GetSetProjectInfo(proj, "RENDER_ENDPOS", eff_e, true)
    r.GetSetProjectInfo(proj, "RENDER_SRATE", 48000, true)
    r.GetSetProjectInfo(proj, "RENDER_TAILFLAG", 0, true)
    r.GetSetProjectInfo(proj, "RENDER_ADDTOPROJ", 0, true)
    r.GetSetProjectInfo(proj, "RENDER_NORMALIZE", 0, true)
    r.GetSetProjectInfo(proj, "RENDER_DITHER", 0, true)
    r.GetSetProjectInfo_String(proj, "RENDER_FILE", queries_dir, true)
    r.GetSetProjectInfo_String(proj, "RENDER_PATTERN", stem, true)
    r.GetSetProjectInfo_String(proj, "RENDER_FORMAT", "ZXZhdxgAAAA=", true) -- 24-bit WAV
    r.GetSetProjectInfo_String(proj, "RENDER_FORMAT2", "", true)

    r.Main_OnCommand(42230, 0) -- Render project using most recent settings, auto-close
  end, debug.traceback)

  -- Unconditionally restore every modified item, track, master, and project render field.
  for i = #saved_item_mutes, 1, -1 do
    pcall(r.SetMediaItemInfo_Value, saved_item_mutes[i].it, "B_MUTE", saved_item_mutes[i].val)
  end
  for i = #saved_track_solos, 1, -1 do
    pcall(r.SetMediaTrackInfo_Value, saved_track_solos[i].tr, "I_SOLO", saved_track_solos[i].val)
  end
  for i = #saved_track_mutes, 1, -1 do
    pcall(r.SetMediaTrackInfo_Value, saved_track_mutes[i].tr, "B_MUTE", saved_track_mutes[i].val)
  end
  for i = #saved_recmon, 1, -1 do
    pcall(r.SetMediaTrackInfo_Value, saved_recmon[i].tr, "I_RECMON", saved_recmon[i].val)
  end
  if saved_master_mute ~= nil and master_tr then
    pcall(r.SetMediaTrackInfo_Value, master_tr, "B_MUTE", saved_master_mute)
  end
  pcall(r.GetSetProjectInfo, proj, "RENDER_SETTINGS", prev_settings, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_BOUNDSFLAG", prev_bounds, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_STARTPOS", prev_spos, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_ENDPOS", prev_epos, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_SRATE", prev_sr, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_TAILFLAG", prev_tailflag, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_ADDTOPROJ", prev_addtoproj, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_NORMALIZE", prev_norm, true)
  pcall(r.GetSetProjectInfo, proj, "RENDER_DITHER", prev_dither, true)
  pcall(r.GetSetProjectInfo_String, proj, "RENDER_FILE", prev_file, true)
  pcall(r.GetSetProjectInfo_String, proj, "RENDER_PATTERN", prev_pat, true)
  pcall(r.GetSetProjectInfo_String, proj, "RENDER_FORMAT", prev_fmt, true)
  pcall(r.GetSetProjectInfo_String, proj, "RENDER_FORMAT2", prev_fmt2, true)
  r.PreventUIRefresh(-1)
  r.UpdateArrange()

  if not ok_run then
    return nil, "Post-FX 渲染失败：" .. tostring(err_run)
  end
  if not r.file_exists(out_wav) then
    return nil, "未生成临时渲染 WAV"
  end

  prune_old_queries(queries_dir)

  local label
  if #sel_items == 1 then
    local take = r.GetActiveTake(sel_items[1])
    local tname = ""
    if take then
      _, tname = r.GetSetMediaItemTakeInfo_String(take, "P_NAME", "", false)
    end
    if not tname or tname == "" then
      tname = "REAPER Item"
    end
    label = string.format("%s [%s-%s] · Post-FX", tname, fmt_clock(eff_s), fmt_clock(eff_e))
  elseif #sel_items > 1 then
    label = string.format("%d 个选中 Item [%s-%s] · Post-FX", #sel_items, fmt_clock(eff_s), fmt_clock(eff_e))
  else
    label = string.format("时间选区 [%s-%s] · Post-FX", fmt_clock(eff_s), fmt_clock(eff_e))
  end

  return {
    path = out_wav,
    start_sec = "",
    end_sec = "",
    label = label,
    mode = "bounce",
  }, nil
end

local function main()
  local proj = 0
  local env_local = os.getenv("LOCALAPPDATA")
  local base_dir = norm_sep((env_local and env_local ~= "") and env_local or r.GetResourcePath())
  local channel = join(base_dir, "AudioSearchTool/reaper-spot")
  local to_whistle = join(channel, "to_whistle")
  local queries_dir = join(channel, "queries")
  local presence_path = join(channel, "whistle_gui.txt")

  local ts_s, ts_e = r.GetSet_LoopTimeRange(false, false, 0, 0, false)
  local has_ts = ((ts_e or 0.0) - (ts_s or 0.0)) >= 0.03
  local sel_items = collect_selected_items(proj)

  if #sel_items == 0 and not has_ts then
    tip("Whistle: 请先选中 Item 或框选时间选区")
    return
  end

  local payload = nil
  if #sel_items == 1 then
    local slice_payload, slice_reason = inspect_direct_slice(sel_items[1], has_ts, ts_s, ts_e)
    if slice_payload then
      payload = slice_payload
    elseif slice_reason == "empty_take"
      or slice_reason == "no_source"
      or slice_reason == "missing_file"
      or slice_reason == "zero_length"
    then
      tip("Whistle: 选中 Item 无有效音频或源文件离线")
      return
    end
  end
  if not payload then
    local b_payload, b_err = render_post_fx_bounce(proj, sel_items, has_ts, ts_s, ts_e, queries_dir)
    if not b_payload then
      tip("Whistle 找同类失败: " .. tostring(b_err))
      return
    end
    payload = b_payload
  end

  r.RecursiveCreateDirectory(to_whistle, 0)
  local rid = string.format("%d-%06d", os.time(), math.floor((r.time_precise() * 1000000) % 1000000))
  local req_path = join(to_whistle, string.format("%013d-%s.req", os.time(), rid))
  local ok_w, err_w = write_kv(req_path, {
    "protocol", PROTOCOL,
    "command", "find_similar",
    "request_id", rid,
    "epoch", os.time(),
    "mode", payload.mode,
    "path", payload.path,
    "start_sec", payload.start_sec,
    "end_sec", payload.end_sec,
    "label", payload.label,
  })
  if not ok_w then
    tip("Whistle 投递失败: " .. tostring(err_w))
    return
  end

  local pres = read_kv(presence_path)
  local pres_fresh = pres
    and pres.protocol == PROTOCOL
    and math.abs(os.time() - to_num(pres.epoch, 0)) <= 15
  if not pres_fresh or pres.protocol == "closed" then
    tip("Whistle 未运行或未响应：请确认 Whistle 音效浏览器已打开（请求已暂存 30 秒）")
  else
    if pres.no_focus == "0" then
      local hwnd_num = to_num(pres.hwnd, 0)
      if hwnd_num > 0 and r.JS_Window_FromAddress and r.JS_Window_SetForeground then
        local ok_w, wh = pcall(r.JS_Window_FromAddress, hwnd_num)
        if ok_w and wh then
          pcall(r.JS_Window_SetForeground, wh)
        end
      end
    end
    if payload.mode == "bounce" then
      tip("已渲染并发送至 Whistle 找同类")
    else
      tip("已发送原声切片至 Whistle 找同类")
    end
  end
end

main()
