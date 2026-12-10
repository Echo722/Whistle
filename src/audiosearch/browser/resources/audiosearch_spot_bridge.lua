-- AudioSearchTool lightweight Spot-to-REAPER bridge (protocol spot1).
-- Completely independent from reaper_mcp_bridge.lua.
-- Polls %LOCALAPPDATA%/AudioSearchTool/reaper-spot/inbox for double-click / Enter
-- spot commands and inserts media items non-destructively at REAPER's edit cursor.

local PROTOCOL = "spot1"
local r = reaper

local MY_ID = string.format("%d-%d", os.time(), math.floor(r.time_precise() * 1000000))
r.SetExtState("AudioSearchSpot", "instance_id", MY_ID, false)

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

local BASE_DIR = norm_sep(os.getenv("LOCALAPPDATA") or r.GetResourcePath())
local CHANNEL = join(BASE_DIR, "AudioSearchTool/reaper-spot")
local INBOX = join(CHANNEL, "inbox")
local OUTBOX = join(CHANNEL, "outbox")
local HEARTBEAT_PATH = join(CHANNEL, "heartbeat.txt")

r.RecursiveCreateDirectory(CHANNEL, 0)
r.RecursiveCreateDirectory(INBOX, 0)
r.RecursiveCreateDirectory(OUTBOX, 0)

local function selected_track_label(proj)
  local tr = r.GetSelectedTrack(proj, 0)
  if not tr then return "(新建轨道)" end
  local _, name = r.GetSetMediaTrackInfo_String(tr, "P_NAME", "", false)
  if name and name ~= "" then return name end
  return "Track " .. tostring(math.floor(r.GetMediaTrackInfo_Value(tr, "IP_TRACKNUMBER")))
end

local function project_label(proj)
  local _, pname = r.GetProjectName(proj, "")
  if pname and pname ~= "" then return pname end
  return "(未命名工程)"
end

local function read_int_config_var(name)
  if r.get_config_var_string then
    local ok, val = r.get_config_var_string(name)
    if ok then
      local n = tonumber(val)
      if n then return math.floor(n) end
    end
  end
  if r.SNM_GetIntConfigVar then
    local sentinel = -2147483648
    local n = r.SNM_GetIntConfigVar(name, sentinel)
    if n and n ~= sentinel then return math.floor(n) end
  end
  return nil
end

local function write_heartbeat(alive)
  local proj = 0
  local copy_val = nil
  local misc_val = nil
  if alive then
    local ok1, v1 = pcall(read_int_config_var, "copyimpmedia")
    if ok1 then copy_val = v1 end
    local ok2, v2 = pcall(read_int_config_var, "miscopts")
    if ok2 then misc_val = v2 end
  end
  write_kv(HEARTBEAT_PATH, {
    "protocol", alive and PROTOCOL or "closed",
    "caps", "loop_src,multitrack",
    "epoch", os.time(),
    "project", project_label(proj),
    "track_name", selected_track_label(proj),
    "cursor", r.GetCursorPositionEx(proj),
    "copyimpmedia", copy_val or "",
    "miscopts", misc_val or "",
  })
end

local function write_receipt(rid, ok, msg, extra)
  local fields = {
    "protocol", PROTOCOL,
    "request_id", rid,
    "ok", ok,
    "message", msg or "",
  }
  if extra then
    for i = 1, #extra do
      fields[#fields + 1] = extra[i]
    end
  end
  write_kv(join(OUTBOX, rid .. ".rcpt"), fields)
end

local function exec_spot(c)
  local rid = c.request_id or ""
  local path = c.path or ""
  if path == "" or not r.file_exists(path) then
    return write_receipt(rid, false, "源文件不存在或不可读")
  end

  local src = r.PCM_Source_CreateFromFile(path)
  if not src then
    return write_receipt(rid, false, "REAPER 无法打开该音频文件")
  end
  local src_len = r.GetMediaSourceLength(src)
  if not src_len or src_len <= 0 then
    r.PCM_Source_Destroy(src)
    return write_receipt(rid, false, "音频时长无效")
  end

  local start_sec = math.max(0.0, tonumber(c.start_sec) or 0.0)
  if start_sec >= src_len then
    start_sec = math.max(0.0, src_len - 0.005)
  end
  local raw_end = tonumber(c.end_sec)
  local end_sec = (raw_end and raw_end > start_sec) and math.min(raw_end, src_len) or src_len
  local span_sec = math.max(0.001, end_sec - start_sec)

  local playrate = 1.0
  local take_pitch = 0.0
  local b_ppitch = 1
  if c.apply_tone == "1" then
    local pitch = math.max(-24.0, math.min(24.0, tonumber(c.pitch_semitones) or 0.0))
    local rate = math.max(0.25, math.min(4.0, tonumber(c.rate) or 1.0))
    if c.preserve_pitch == "1" then
      playrate = rate
      take_pitch = pitch
      b_ppitch = 1
    else
      playrate = rate * (2.0 ^ (pitch / 12.0))
      take_pitch = 0.0
      b_ppitch = 0
    end
  end
  local item_len = span_sec / math.max(playrate, 0.01)
  local take_name = (c.take_name and c.take_name ~= "") and c.take_name or path:match("([^/\\]+)$") or "Audio"

  local proj = 0
  local pos = r.GetCursorPositionEx(proj)
  local track = r.GetSelectedTrack(proj, 0)
  local source_owned = false
  local track_name = ""

  r.PreventUIRefresh(1)
  r.Undo_BeginBlock2(proj)
  local ok, err = xpcall(function()
    if not track then
      local idx = r.CountTracks(proj)
      r.InsertTrackAtIndex(idx, true)
      track = r.GetTrack(proj, idx)
      if not track then error("无法新建轨道") end
      r.SetOnlyTrackSelected(track)
    end

    local item = r.AddMediaItemToTrack(track)
    if not item then error("无法创建 Media Item") end
    local take = r.AddTakeToMediaItem(item)
    if not take then error("无法创建 Take") end

    r.SetMediaItemTake_Source(take, src)
    source_owned = true
    r.SetMediaItemInfo_Value(item, "D_POSITION", pos)
    r.SetMediaItemInfo_Value(item, "D_LENGTH", item_len)
    r.SetMediaItemInfo_Value(item, "B_LOOPSRC", (c.loop_src == "1") and 1 or 0)
    r.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", start_sec)
    r.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", playrate)
    r.SetMediaItemTakeInfo_Value(take, "D_PITCH", take_pitch)
    r.SetMediaItemTakeInfo_Value(take, "B_PPITCH", b_ppitch)
    r.GetSetMediaItemTakeInfo_String(take, "P_NAME", take_name, true)
    r.SelectAllMediaItems(proj, false)
    r.SetMediaItemSelected(item, true)
    r.UpdateItemInProject(item)

    if c.move_cursor ~= "0" then
      r.SetEditCurPos2(proj, pos + item_len, true, false)
    end

    local _, tname = r.GetSetMediaTrackInfo_String(track, "P_NAME", "", false)
    if tname and tname ~= "" then
      track_name = tname
    else
      track_name = "Track " .. tostring(math.floor(r.GetMediaTrackInfo_Value(track, "IP_TRACKNUMBER")))
    end
  end, debug.traceback)
  r.Undo_EndBlock2(proj, "AudioSearch Spot: " .. take_name, -1)
  r.PreventUIRefresh(-1)
  r.UpdateArrange()

  if not ok then
    if not source_owned then pcall(r.PCM_Source_Destroy, src) end
    return write_receipt(rid, false, "插入 REAPER 失败: " .. tostring(err))
  end

  -- Trigger REAPER async missing-peak build so newly spotted items render waveforms immediately.
  pcall(r.Main_OnCommand, 40047, 0)

  write_receipt(rid, true, "ok", {
    "track_name", track_name,
    "position", pos,
    "length", item_len,
  })
end

local function add_full_file_item(track, src, pos, len_sec, take_name, loop_flag)
  local item = r.AddMediaItemToTrack(track)
  if not item then error("无法创建 Media Item") end
  local take = r.AddTakeToMediaItem(item)
  if not take then error("无法创建 Take") end
  r.SetMediaItemTake_Source(take, src)
  r.SetMediaItemInfo_Value(item, "D_POSITION", pos)
  r.SetMediaItemInfo_Value(item, "D_LENGTH", len_sec)
  r.SetMediaItemInfo_Value(item, "B_LOOPSRC", loop_flag and 1 or 0)
  r.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", 0.0)
  r.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", 1.0)
  r.SetMediaItemTakeInfo_Value(take, "D_PITCH", 0.0)
  r.GetSetMediaItemTakeInfo_String(take, "P_NAME", take_name, true)
  r.SetMediaItemSelected(item, true)
  r.UpdateItemInProject(item)
  return item
end

local function exec_spot_multitrack(c)
  local rid = c.request_id or ""
  local master_path = c.master_path or c.path or ""
  if master_path == "" or not r.file_exists(master_path) then
    return write_receipt(rid, false, "合成总轨文件不存在或不可读")
  end

  local stem_count = math.max(0, math.min(16, math.floor(tonumber(c.stem_count) or 0)))
  local stems = {}
  for i = 1, stem_count do
    local sp = c["stem_path_" .. tostring(i)] or ""
    local sn = c["stem_name_" .. tostring(i)] or ("Stem " .. tostring(i))
    if sp ~= "" and r.file_exists(sp) then
      stems[#stems + 1] = { path = sp, name = sn }
    end
  end

  if #stems == 0 then
    c.path = master_path
    c.apply_tone = "0"
    return exec_spot(c)
  end

  local master_src = r.PCM_Source_CreateFromFile(master_path)
  if not master_src then
    return write_receipt(rid, false, "REAPER 无法打开合成总轨音频")
  end
  local master_len = r.GetMediaSourceLength(master_src)
  if not master_len or master_len <= 0 then
    r.PCM_Source_Destroy(master_src)
    return write_receipt(rid, false, "合成总轨时长无效")
  end

  local stem_sources = {}
  for i = 1, #stems do
    local s_src = r.PCM_Source_CreateFromFile(stems[i].path)
    if not s_src then
      r.PCM_Source_Destroy(master_src)
      for j = 1, #stem_sources do pcall(r.PCM_Source_Destroy, stem_sources[j].src) end
      return write_receipt(rid, false, "REAPER 无法打开分轨音频: " .. tostring(stems[i].name))
    end
    local s_len = r.GetMediaSourceLength(s_src)
    stem_sources[#stem_sources + 1] = {
      src = s_src,
      len = (s_len and s_len > 0) and s_len or master_len,
      name = stems[i].name,
      owned = false,
    }
  end

  local group_name = (c.group_name and c.group_name ~= "") and c.group_name
    or (master_path:match("([^/\\]+)%.%w+$") or "Pad_Take")
  local mute_stems = (c.mute_stems ~= "0")
  local proj = 0
  local pos = r.GetCursorPositionEx(proj)
  local sel_track = r.GetSelectedTrack(proj, 0)
  local insert_base = r.CountTracks(proj)
  if sel_track then
    local sel_num = math.floor(r.GetMediaTrackInfo_Value(sel_track, "IP_TRACKNUMBER"))
    if sel_num >= 1 then insert_base = sel_num end
  end

  local master_owned = false
  local mix_track_label = "[Mix] " .. group_name

  r.PreventUIRefresh(1)
  r.Undo_BeginBlock2(proj)
  local ok, err = xpcall(function()
    r.SelectAllMediaItems(proj, false)

    -- 1. Insert Master Mix track (active & audible immediately)
    r.InsertTrackAtIndex(insert_base, true)
    local mix_track = r.GetTrack(proj, insert_base)
    if not mix_track then error("无法创建总轨") end
    r.GetSetMediaTrackInfo_String(mix_track, "P_NAME", mix_track_label, true)
    r.SetMediaTrackInfo_Value(mix_track, "I_FOLDERDEPTH", 0)
    add_full_file_item(mix_track, master_src, pos, master_len, group_name, false)
    master_owned = true

    -- 2. Insert Stems Folder parent track (muted by default to avoid double-summing with [Mix])
    local folder_idx = insert_base + 1
    r.InsertTrackAtIndex(folder_idx, true)
    local folder_track = r.GetTrack(proj, folder_idx)
    if not folder_track then error("无法创建分轨文件夹轨") end
    r.GetSetMediaTrackInfo_String(folder_track, "P_NAME", group_name .. " Stems", true)
    r.SetMediaTrackInfo_Value(folder_track, "I_FOLDERDEPTH", 1)
    r.SetMediaTrackInfo_Value(folder_track, "I_FOLDERCOMPACT", 1)
    if mute_stems then
      r.SetMediaTrackInfo_Value(folder_track, "B_MUTE", 1)
    end

    -- 3. Insert each aligned stem child track; last child closes the folder (-1 net 0 depth delta)
    for i = 1, #stem_sources do
      local child_idx = folder_idx + i
      r.InsertTrackAtIndex(child_idx, true)
      local child_track = r.GetTrack(proj, child_idx)
      if not child_track then error("无法创建分轨子轨") end
      local entry = stem_sources[i]
      r.GetSetMediaTrackInfo_String(child_track, "P_NAME", entry.name, true)
      local depth_delta = (i == #stem_sources) and -1 or 0
      r.SetMediaTrackInfo_Value(child_track, "I_FOLDERDEPTH", depth_delta)
      add_full_file_item(child_track, entry.src, pos, entry.len, entry.name, false)
      entry.owned = true
    end

    r.SetOnlyTrackSelected(mix_track)
    if c.move_cursor ~= "0" then
      r.SetEditCurPos2(proj, pos + master_len, true, false)
    end
  end, debug.traceback)
  r.Undo_EndBlock2(proj, "AudioSearch Spot Multitrack: " .. group_name, -1)
  r.PreventUIRefresh(-1)
  r.UpdateArrange()

  if not ok then
    if not master_owned then pcall(r.PCM_Source_Destroy, master_src) end
    for i = 1, #stem_sources do
      if not stem_sources[i].owned then pcall(r.PCM_Source_Destroy, stem_sources[i].src) end
    end
    return write_receipt(rid, false, "插入多轨 REAPER 失败: " .. tostring(err))
  end

  pcall(r.Main_OnCommand, 40047, 0)

  write_receipt(rid, true, "ok", {
    "track_name", mix_track_label .. " (+" .. tostring(#stem_sources) .. " 分轨)",
    "position", pos,
    "length", master_len,
    "stem_count", #stem_sources,
  })
end

local unreadable = {}
local function poll_inbox()
  local names = {}
  r.EnumerateFiles(INBOX, -1)
  local i = 0
  while true do
    local name = r.EnumerateFiles(INBOX, i)
    if not name then break end
    if name:sub(-4) == ".cmd" then names[#names + 1] = name end
    i = i + 1
  end
  table.sort(names)
  for n = 1, math.min(#names, 4) do
    local full = join(INBOX, names[n])
    local c = read_kv(full)
    if not c or c["end"] ~= "1" then
      unreadable[full] = (unreadable[full] or 0) + 1
      if unreadable[full] >= 15 then
        os.remove(full)
        unreadable[full] = nil
      end
    else
      unreadable[full] = nil
      if os.remove(full) then
        if c.protocol == PROTOCOL and c.command == "spot" and c.request_id then
          local ok, err = pcall(exec_spot, c)
          if not ok then
            write_receipt(c.request_id, false, "桥脚本异常: " .. tostring(err))
          end
        elseif c.protocol == PROTOCOL and c.command == "spot_multitrack" and c.request_id then
          local ok, err = pcall(exec_spot_multitrack, c)
          if not ok then
            write_receipt(c.request_id, false, "桥脚本异常: " .. tostring(err))
          end
        elseif c.request_id then
          write_receipt(c.request_id, false, "无效命令")
        end
      end
    end
  end
end

local last_hb = -1.0
local last_poll = -1.0

local function loop()
  if r.GetExtState("AudioSearchSpot", "instance_id") ~= MY_ID then
    return
  end
  local now = r.time_precise()
  if now - last_poll >= 0.03 then
    last_poll = now
    pcall(poll_inbox)
  end
  if now - last_hb >= 0.8 then
    last_hb = now
    pcall(write_heartbeat, true)
  end
  r.defer(loop)
end

r.atexit(function()
  if r.GetExtState("AudioSearchSpot", "instance_id") == MY_ID then
    pcall(write_heartbeat, false)
  end
end)

pcall(write_heartbeat, true)
r.defer(loop)
