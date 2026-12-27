#pragma once

// A shallow snapshot of explicit dependencies for an inference graph.
// Compare object identities without calling Ruby equality methods. The
// caller chooses which nested objects and tensors to watch.
namespace mlx_ruby::state_guard {
static VALUE guard_class;

struct Guard {
  struct Entry {
    VALUE object;
    // Index after this object's entries in fields, or a tensor index.
    size_t index;
  };
  std::vector<Entry> objects;
  std::vector<VALUE> fields;
  // A retained handle prevents descriptor address reuse after array[]=.
  std::vector<mx::array> tensors;

  static int save_field(VALUE key, VALUE value, VALUE ptr) {
    auto& fields = reinterpret_cast<Guard*>(ptr)->fields;
    fields.push_back(key);
    fields.push_back(value);
    return ST_CONTINUE;
  }

  static int save_ivar(ID name, VALUE value, st_data_t ptr) {
    return save_field(ID2SYM(name), value, ptr);
  }

  bool add(VALUE owner) {
    if (rb_class_of(owner) != rb_obj_class(owner)) {
      return false;
    }
    if (rb_class_of(owner) == cArray) {
      auto tensor = array_handle(owner);
      if (tensor.is_tracer()) {
        return false;
      }
      objects.push_back({owner, tensors.size()});
      tensors.push_back(std::move(tensor));
      return true;
    }
    const auto ptr = reinterpret_cast<VALUE>(this);
    if (rb_class_of(owner) == rb_cArray) {
      for (long i = 0; i < RARRAY_LEN(owner); ++i) {
        fields.push_back(rb_ary_entry(owner, i));
      }
    } else if (rb_class_of(owner) == rb_cHash) {
      rb_hash_foreach(owner, save_field, ptr);
    } else if (rb_class_of(owner) == rb_cString) {
      fields.push_back(rb_str_new_frozen(owner));
    } else if (RB_TYPE_P(owner, T_OBJECT)) {
      rb_ivar_foreach(owner, save_ivar, ptr);
    } else {
      return false;
    }
    objects.push_back({owner, fields.size()});
    return true;
  }

  struct Cursor {
    const std::vector<VALUE>& fields;
    size_t pos = 0;
    bool match = true;

    static int check(VALUE key, VALUE value, VALUE ptr) {
      auto& c = *reinterpret_cast<Cursor*>(ptr);
      if (c.pos + 1 >= c.fields.size() || c.fields[c.pos] != key || c.fields[c.pos + 1] != value) {
        c.match = false;
        return ST_STOP;
      }
      c.pos += 2;
      return ST_CONTINUE;
    }

    static int check_ivar(ID name, VALUE value, st_data_t ptr) {
      return check(ID2SYM(name), value, ptr);
    }
  };

  bool unchanged() const {
    Cursor cursor{fields};
    const auto ptr = reinterpret_cast<VALUE>(&cursor);
    for (auto [owner, index] : objects) {
      const VALUE klass = rb_class_of(owner);
      if (klass != rb_obj_class(owner)) {
        return false;
      }
      if (klass == cArray) {
        const auto& current = array_reference(owner);
        if (current.id() != tensors[index].id() || current.is_tracer()) {
          return false;
        }
        continue;
      }
      const size_t count = index - cursor.pos;
      if (klass == rb_cArray) {
        if (static_cast<size_t>(RARRAY_LEN(owner)) != count ||
            (count && std::memcmp(RARRAY_CONST_PTR(owner), fields.data() + cursor.pos,
                                 count * sizeof(VALUE)) != 0)) {
          return false;
        }
        cursor.pos = index;
      } else if (klass == rb_cHash) {
        if (RHASH_SIZE(owner) * 2 != count) {
          return false;
        }
        rb_hash_foreach(owner, Cursor::check, ptr);
      } else if (klass == rb_cString) {
        VALUE saved = fields[cursor.pos++];
        if (rb_enc_get_index(owner) != rb_enc_get_index(saved) || !rb_str_equal(owner, saved)) {
          return false;
        }
      } else {
        if (rb_ivar_count(owner) * 2 != count) {
          return false;
        }
        rb_ivar_foreach(owner, Cursor::check_ivar, ptr);
      }
      if (!cursor.match || cursor.pos != index) {
        return false;
      }
    }
    return true;
  }
};

static void mark(void* ptr) {
  auto* guard = static_cast<Guard*>(ptr);
  for (auto& entry : guard->objects) {
    rb_gc_mark(entry.object);
  }
  for (VALUE field : guard->fields) {
    rb_gc_mark(field);
  }
}

static size_t memsize(const void* ptr) {
  auto* guard = static_cast<const Guard*>(ptr);
  return sizeof(Guard) + guard->objects.capacity() * sizeof(Guard::Entry) +
      guard->fields.capacity() * sizeof(VALUE) + guard->tensors.capacity() * sizeof(mx::array);
}

static const rb_data_type_t guard_type = {
    "MLX::Core::CaptureGuard",
    {mark, [](void* p) { delete static_cast<Guard*>(p); }, memsize, nullptr, nullptr},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY,
};

static VALUE capture(VALUE, VALUE objects) {
  Check_Type(objects, T_ARRAY);
  return with_mlx_errors([&]() -> VALUE {
    Guard* guard = new Guard;
    VALUE result = TypedData_Wrap_Struct(guard_class, &guard_type, guard);
    guard->objects.reserve(RARRAY_LEN(objects));
    for (long i = 0; i < RARRAY_LEN(objects); ++i) {
      if (!guard->add(rb_ary_entry(objects, i))) {
        return Qnil;
      }
    }
    return result;
  });
}

static VALUE unchanged(VALUE self) {
  Guard* guard = nullptr;
  TypedData_Get_Struct(self, Guard, &guard_type, guard);
  return with_mlx_errors([&]() { return guard->unchanged() ? Qtrue : Qfalse; });
}

static void init(VALUE core) {
  guard_class = rb_define_class_under(core, "CaptureGuard", rb_cObject);
  rb_undef_alloc_func(guard_class);
  rb_define_method(guard_class, "unchanged?", RUBY_METHOD_FUNC(unchanged), 0);
  rb_define_singleton_method(core, "capture_guard", RUBY_METHOD_FUNC(capture), 1);
}
}  // namespace mlx_ruby::state_guard
