-- Reinforcement-learning bridge for mk64_ai/rl_env.py (BizHawkBackend).
-- Run this INSTEAD of live.lua / bridge.lua / record.lua. Only P2 is controlled; RAM is never written.
--
-- Python writes runtime/rl/rl_cmd.txt:
--   RESET <episode> <seq> <state_name>     load a saved state and observe
--   STEP  <episode> <seq> x y A B Z R      hold this P2 pad for 6 frames, then observe
--   SNAP  <episode> <seq> <name>           save the current state to runtime/rl/states/<name>.State
--   END
-- Lua answers in runtime/rl/rl_obs.txt:
--   <episode> <seq> OK|ERROR <frame>
--   <telemetry json or error text>
--   END
-- Unlike live.lua, no screenshot is saved per step, so training runs much faster.
local project = "C:/Users/hoho2/PycharmProjects/Mariokart/"
local root = project .. "runtime/rl/"
local telemetry = dofile(project .. "bizhawk/telemetry.lua")

-- Run the emulator as fast as possible while training (ignored if unsupported).
local FAST = true

local function read(path)
    local f = io.open(path, "r")
    if not f then return nil end
    local s = f:read("*a"); f:close(); return s
end
local function write(name, value)
    -- write to a temp file first, then replace, so Python never reads half a file
    local tmp = root .. name .. ".tmp"
    local f = assert(io.open(tmp, "w"), "Create runtime/rl first (python creates it)")
    assert(f:write(value)); assert(f:close())
    os.remove(root .. name)
    assert(os.rename(tmp, root .. name))
end
local function release()
    joypad.setanalog({["X Axis"]="", ["Y Axis"]=""}, 2)
end
local function answer(episode, seq, ok, body)
    write("rl_obs.txt", string.format("%s %s %s %d\n%s\nEND\n", episode, seq, ok and "OK" or "ERROR",
                                       emu.framecount(), (body:gsub("[\r\n]", " "))))
end
local function file_exists(path)
    local f = io.open(path, "rb")
    if f then f:close() return true end
    return false
end
local function find_state(name)
    assert(name:match("^[%w_%-]+%.State$") or name:match("^[%w_%-]+$"), "Invalid state name")
    if not name:match("%.State$") then name = name .. ".State" end
    for _, folder in ipairs({root .. "states/", project .. "runtime/live/"}) do
        if file_exists(folder .. name) then return folder .. name end
    end
    error("State not found: " .. name)
end

local function observe(episode, seq)
    local ok, obs = pcall(telemetry.observe, episode, tonumber(seq))
    if not ok then error("telemetry: " .. tostring(obs)) end
    return obs
end

local function do_reset(episode, seq, state)
    client.pause(); release()
    assert(savestate.load(find_state(state), true), "Could not load state")
    client.pause(); release()
    local track_ok, track = pcall(telemetry.track, episode)
    if not track_ok then error("track: " .. tostring(track)) end
    write("rl_track.json", track)
    return observe(episode, seq)
end

local function do_step(episode, seq, x, y, a, b, z, r)
    x, y = tonumber(x), tonumber(y)
    assert(math.abs(x) <= 127 and math.abs(y) <= 127, "Stick out of range")
    local before = emu.framecount()
    client.unpause()
    for i = 1, 6 do
        joypad.set({A=a=="1", B=b=="1", Z=z=="1", R=r=="1", L=false, Start=false,
                    ["A Up"]=false, ["A Down"]=false, ["A Left"]=false, ["A Right"]=false,
                    ["DPad U"]=false, ["DPad D"]=false, ["DPad L"]=false, ["DPad R"]=false,
                    ["C Up"]=false, ["C Down"]=false, ["C Left"]=false, ["C Right"]=false}, 2)
        joypad.setanalog({["X Axis"]=x, ["Y Axis"]=y}, 2)
        emu.frameadvance()
    end
    client.pause(); release()
    assert(emu.framecount() == before + 6, "Frame mismatch")
    return observe(episode, seq)
end

local function do_snap(name)
    assert(name:match("^[%w_%-]+$"), "Invalid snapshot name")
    assert(savestate.save(root .. "states/" .. name .. ".State", true), "Could not save state")
    return '{"saved":"' .. name .. '"}'
end

local function handle(text)
    local lines = {}
    for line in text:gmatch("[^\r\n]+") do lines[#lines+1] = line end
    if #lines ~= 2 or lines[2] ~= "END" then return nil end
    local parts = {}
    for word in lines[1]:gmatch("%S+") do parts[#parts+1] = word end
    local command, episode, seq = parts[1], parts[2], parts[3]
    if not (command and episode and seq) then return nil end
    local ok, body = pcall(function()
        if command == "RESET" and #parts == 4 then return do_reset(episode, seq, parts[4]) end
        if command == "STEP" and #parts == 9 then
            return do_step(episode, seq, parts[4], parts[5], parts[6], parts[7], parts[8], parts[9])
        end
        if command == "SNAP" and #parts == 4 then return do_snap(parts[4]) end
        error("Bad command: " .. lines[1])
    end)
    answer(episode, seq, ok, ok and body or tostring(body))
    return seq
end

local closed = false
local function cleanup()
    if closed then return end
    closed = true
    release(); client.pause()
    if FAST then pcall(client.speedmode, 100) end
    write("rl_ready.txt", "RL STOPPED\n")
end
event.onexit(cleanup, "MK64 rl cleanup")

-- create runtime/rl/states on first use (Windows cmd mkdir also creates parent folders)
if not file_exists(root .. "states/.keep") then
    local folder = (root .. "states"):gsub("/", "\\")
    os.execute('mkdir "' .. folder .. '" 2>NUL')
    local keep = io.open(root .. "states/.keep", "w")
    if keep then keep:close() end
end
if FAST then pcall(client.speedmode, 800) end
release(); client.pause()
os.remove(root .. "rl_cmd.txt")
write("rl_ready.txt", "RL READY " .. tostring(os.time()) .. "\n")
console.log("RL READY: waiting for mk64_ai/rl_env.py. Game paused. Do not run live.lua at the same time.")

local last_seq = nil
while true do
    local text = read(root .. "rl_cmd.txt")
    if text then
        local seq = text:match("^%S+ %S+ (%d+)")
        if seq and seq ~= last_seq then
            local handled = handle(text)
            if handled then last_seq = handled end
        end
    end
    emu.yield()
end
