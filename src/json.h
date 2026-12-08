// Minimal JSON reader for the engine file header (trusted input written by tools/convert.py).
#pragma once
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Json {
  enum Type { Null, Num, Str, Arr, Obj, Bool } type = Null;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  const Json& operator[](const std::string& k) const {
    auto it = obj.find(k);
    if (it == obj.end()) throw std::runtime_error("json: missing key " + k);
    return it->second;
  }
  bool has(const std::string& k) const { return obj.count(k) > 0; }
  long long i() const { return static_cast<long long>(num); }

  static Json parse(const std::string& s) {
    size_t p = 0;
    Json j = value(s, p);
    return j;
  }

 private:
  static void ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\t' || s[p] == '\r')) p++;
  }
  static void expect(const std::string& s, size_t& p, char c) {
    ws(s, p);
    if (p >= s.size() || s[p] != c) throw std::runtime_error(std::string("json: expected ") + c);
    p++;
  }
  static std::string string(const std::string& s, size_t& p) {
    expect(s, p, '"');
    std::string out;
    while (p < s.size() && s[p] != '"') {
      if (s[p] == '\\') p++;  // header has no escapes beyond \" and \\ (names are ASCII)
      out += s[p++];
    }
    p++;
    return out;
  }
  static Json value(const std::string& s, size_t& p) {
    ws(s, p);
    Json j;
    if (p >= s.size()) throw std::runtime_error("json: eof");
    const char c = s[p];
    if (c == '{') {
      j.type = Obj;
      p++;
      ws(s, p);
      if (s[p] == '}') return p++, j;
      while (true) {
        std::string k = string(s, p);
        expect(s, p, ':');
        j.obj[k] = value(s, p);
        ws(s, p);
        if (s[p++] == '}') break;
      }
    } else if (c == '[') {
      j.type = Arr;
      p++;
      ws(s, p);
      if (s[p] == ']') return p++, j;
      while (true) {
        j.arr.push_back(value(s, p));
        ws(s, p);
        if (s[p++] == ']') break;
      }
    } else if (c == '"') {
      j.type = Str;
      j.str = string(s, p);
    } else if (s.compare(p, 4, "true") == 0 || s.compare(p, 5, "false") == 0) {
      j.type = Bool;
      j.num = s[p] == 't';
      p += s[p] == 't' ? 4 : 5;
    } else if (s.compare(p, 4, "null") == 0) {
      p += 4;
    } else {
      j.type = Num;
      char* end = nullptr;
      j.num = strtod(s.c_str() + p, &end);
      if (end == s.c_str() + p) throw std::runtime_error("json: bad value");
      p = end - s.c_str();
    }
    return j;
  }
};
